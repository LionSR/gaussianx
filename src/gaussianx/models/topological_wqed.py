r"""Topological waveguide QED in a photonic Su–Schrieffer–Heeger bath (`arXiv:1811.04390`).

Implements the analytical and numerical kernels for quantum emitters (QEs) coupled
to a one-dimensional photonic Su–Schrieffer–Heeger (SSH) waveguide from M. Bello,
G. Platero, J. I. Cirac, and A. González-Tudela, *Unconventional quantum optics in
topological waveguide QED*, Science Advances **5**, eaaw0297 (2019). Equation
numbers follow `arXiv:1811.04390v2`.

- **SSH band structure and topology:** Bloch coupling $f(k)$, dispersion $\pm\omega(k)$,
  Bloch phase $\phi(k)$, group velocity, discretized Wilson-loop Zak phase
  $\mathcal{Z} \in \{0, \pi\}$, winding number $\nu \in \{0, 1\}$, and chiral bound-state
  localization length $\xi(\delta) = 1 / \ln[(1 + |\delta|) / (1 - |\delta|)]$.
- **Exact complex Green's functions and self-energies:** Branch-cut-free first- and
  second-Riemann-sheet propagators $G_{AA/BB}(z, x)$, $G_{AB/BA}(z, x)$ and single-
  or two-emitter self-energies $\Sigma_e(z)$, $\Sigma_{\pm}^{\alpha\beta}(z)$ analytic
  on $\mathbb{C} \setminus ([-2J, -2|\delta|J] \cup [2|\delta|J, 2J])$.
- **Bound states, contour decomposition, and finite-bath dynamics:** Exact single- and
  two-emitter bound states via `gaussianx.solvers.bracketed`, complex-plane contour
  decomposition into bound states, second-sheet unstable poles, and four branch-cut
  detours via `gaussianx.quadrature.QuadratureGrid`, exact single-excitation SSH+QE
  real-time propagation and disorder analysis, and finite-bath extended Green-function
  edge-state poles.
- **Effective topological dipolar spin chain ($N_e \le 20$):** Bipartite chiral XY
  Hamiltonian $H_{\mathrm{spin}}$ mapped to `gaussianx.operator.SpinHamiltonian`,
  `OperatorSum` (for exact `gaussianx.fock` validation), the $\xi \to 0^+$ free-fermion
  `gaussianx.vqs.FermionGaussian` limit, and pure-JAX exact $U(1)$-sector Lanczos ED
  via `gaussianx.geometry.krylov.lanczos_ground_state_restarted`.
- **Single-photon scattering:** Exact closed-form unitary transmission and reflection
  amplitudes $(t, r)$ for one and two emitters ($|t|^2 + |r|^2 = 1$), super/subradiant
  detunings, and V-type EIT peak frequencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import math

import jax
import jax.numpy as jnp
from jax import Array
import jax.scipy.linalg as jlinalg
import numpy as np

from ..geometry.krylov import krylov_expm_multiply, lanczos_ground_state_restarted
from ..operator import OperatorSum, SpinHamiltonian, local_spin_word
from ..quadrature import QuadratureGrid
from ..solvers import bracketed, newton
from ..vqs import FermionGaussian


# ---------------------------------------------------------------------------
# Parameters & result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SingleQEBoundState:
    r"""Single-emitter bound-state energy, residue, localization length, and profile."""

    energy: float
    residue: float
    inv_length: float
    C_e: float
    C_a: np.ndarray
    C_b: np.ndarray
    j_cells: np.ndarray


@dataclass(frozen=True, slots=True)
class ContourDecomposition:
    r"""Complex-plane contour decomposition of the single-emitter amplitude $C_e(t)$."""

    t: float
    C_e: complex
    bs_poles: np.ndarray
    bs_residues: np.ndarray
    bs_contributions: np.ndarray
    up_poles: np.ndarray
    up_residues: np.ndarray
    up_contributions: np.ndarray
    bc_edges: np.ndarray
    bc_contributions: np.ndarray


@dataclass(frozen=True, slots=True)
class SpinChainPhaseDiagram:
    r"""Exact ground-state phase diagram of the chiral topological dipolar spin chain."""

    n_cells: int
    n_emitters: int
    xi_grid: np.ndarray
    mu_grid: np.ndarray
    sector_energies: np.ndarray  # (n_xi, n_sectors) for n_up = n_cells..2*n_cells
    sector_residuals: np.ndarray  # eigen-residual |H psi - E psi| of each sector solve
    n_up_values: np.ndarray
    magnetization: np.ndarray  # (n_mu, n_xi) average <sum sigma_z> / N_e


# ---------------------------------------------------------------------------
# SSH Bloch dispersion, phase, and topology
# ---------------------------------------------------------------------------


def ssh_bloch_coupling(k: Array | float, J: Array | float = 1.0, delta: Array | float = 0.2) -> Array:
    r"""Off-diagonal Bloch coupling $f(k) = -J[(1 + \delta) + (1 - \delta) e^{-ik}]$."""
    k_arr = jnp.asarray(k)
    return -jnp.asarray(J) * ((1.0 + jnp.asarray(delta)) + (1.0 - jnp.asarray(delta)) * jnp.exp(-1j * k_arr))


def ssh_dispersion(k: Array | float, J: Array | float = 1.0, delta: Array | float = 0.2) -> Array:
    r"""Positive SSH band dispersion $\omega(k) = J\sqrt{2(1 + \delta^2) + 2(1 - \delta^2)\cos k}$."""
    J_arr = jnp.asarray(J)
    d_arr = jnp.asarray(delta)
    arg = 2.0 * (1.0 + d_arr**2) + 2.0 * (1.0 - d_arr**2) * jnp.cos(jnp.asarray(k))
    return jnp.abs(J_arr) * jnp.sqrt(jnp.maximum(arg, 0.0))


def ssh_bloch_phase(k: Array | float, J: Array | float = 1.0, delta: Array | float = 0.2) -> Array:
    r"""Bloch phase $\phi(k) = \arg f(k) \in (-\pi, \pi]$ such that $f(k) = \omega(k) e^{i\phi(k)}$."""
    return jnp.angle(ssh_bloch_coupling(k, J=J, delta=delta))


def ssh_group_velocity(
    k: Array | float,
    J: Array | float = 1.0,
    delta: Array | float = 0.2,
    *,
    band: int = 1,
) -> Array:
    r"""Band group velocity $v_g(k) = \pm \frac{\mathrm{d}\omega}{\mathrm{d}k} = \mp \frac{J^2(1 - \delta^2)\sin k}{\omega(k)}$."""
    J_arr = jnp.asarray(J)
    d_arr = jnp.asarray(delta)
    w = ssh_dispersion(k, J=J_arr, delta=d_arr)
    safe_w = jnp.where(w > 0.0, w, 1.0)
    dw = -(J_arr**2) * (1.0 - d_arr**2) * jnp.sin(jnp.asarray(k)) / safe_w
    return jnp.where(w > 0.0, float(band) * dw, 0.0)


def ssh_band_edges(J: float = 1.0, delta: float = 0.2) -> tuple[float, float, float, float]:
    r"""Return ordered band edges $(-2J, -2|\delta|J, +2|\delta|J, +2J)$."""
    J_f = abs(float(J))
    ad = abs(float(delta))
    return (-2.0 * J_f, -2.0 * ad * J_f, 2.0 * ad * J_f, 2.0 * J_f)


def ssh_winding_number(delta: float) -> int:
    r"""Bulk topological winding number $\nu \in \{0, 1\}$ ($\nu = 0$ for $\delta > 0$, $\nu = 1$ for $\delta < 0$)."""
    d = float(delta)
    if d == 0.0:
        raise ValueError("Winding number is undefined at the gap-closing point delta = 0.")
    return 1 if d < 0.0 else 0


def ssh_zak_phase(delta: float, *, n_k: int = 256) -> float:
    r"""Discretized Wilson-loop Zak phase $\mathcal{Z} \in [0, 2\pi)$ ($\mathcal{Z} = 0$ trivial, $\mathcal{Z} = \pi$ topological)."""
    d = float(delta)
    if d == 0.0:
        raise ValueError("Zak phase is undefined at the gap-closing point delta = 0.")
    ks = np.linspace(-np.pi, np.pi, int(n_k), endpoint=False)
    fk = -((1.0 + d) + (1.0 - d) * np.exp(-1j * ks))
    phi = np.angle(fk)
    # Lower-band Bloch states |u_-(k)> = (1/sqrt(2)) (1, -exp(-i phi(k)))^T
    u_vecs = np.stack([np.ones_like(phi), -np.exp(-1j * phi)], axis=-1) / math.sqrt(2.0)
    overlaps = np.sum(np.conj(u_vecs) * np.roll(u_vecs, -1, axis=0), axis=-1)
    # Discrete Berry phase -Im log prod <u_k | u_{k+dk}> in [0, 2pi)
    zak = float(-np.sum(np.angle(overlaps))) % (2.0 * math.pi)
    # Snap tiny wrap near 2pi to 0
    if abs(zak - 2.0 * math.pi) < 1e-10:
        zak = 0.0
    return zak


def chiral_localization_length(delta: Array | float) -> Array:
    r"""Exact chiral mid-gap bound-state localization length $\xi(\delta) = 1 / \ln\!\left(\frac{1 + |\delta|}{1 - |\delta|}\right)$."""
    ad = jnp.abs(jnp.asarray(delta, dtype=jnp.float64))
    return 1.0 / jnp.log((1.0 + ad) / (1.0 - ad))


# ---------------------------------------------------------------------------
# Exact complex Green's functions & self-energies (1st & 2nd Riemann sheets)
# ---------------------------------------------------------------------------


def ssh_branch_sqrt(z: Array | complex, J: Array | float = 1.0, delta: Array | float = 0.2) -> Array:
    r"""Factorized branch-cut square root $D_{\mathrm{I}}(z) = \sqrt{z^4 - 4J^2(1+\delta^2)z^2 + 16J^4\delta^2}$.

    Defined as $\sqrt{z - 2J}\sqrt{z - 2|\delta|J}\sqrt{z + 2|\delta|J}\sqrt{z + 2J}$
    using the principal square root, making $D_{\mathrm{I}}(z)$ analytic everywhere on
    $\mathbb{C} \setminus ([-2J, -2|\delta|J] \cup [2|\delta|J, 2J])$ with $D_{\mathrm{I}}(z) \sim +z^2$
    as $|z| \to \infty$ and $D_{\mathrm{I}}(0) = -4|\delta|J^2$.
    """
    z_c = jnp.asarray(z, dtype=jnp.complex128)
    J_f = jnp.abs(jnp.asarray(J, dtype=jnp.float64))
    ad = jnp.abs(jnp.asarray(delta, dtype=jnp.float64))
    e_out = 2.0 * J_f
    e_in = 2.0 * ad * J_f
    return (
        jnp.sqrt(z_c - e_out)
        * jnp.sqrt(z_c - e_in)
        * jnp.sqrt(z_c + e_in)
        * jnp.sqrt(z_c + e_out)
    )


def ssh_decay_root(
    z: Array | complex,
    J: Array | float = 1.0,
    delta: Array | float = 0.2,
    *,
    sheet: int = 1,
) -> Array:
    r"""Spatial decay root $y(z)$ satisfying $|y(z)| < 1$ everywhere on the first Riemann sheet.

    Uses the rationalized identity $y_{\mathrm{I}}(z) = \frac{2J^2(1 - \delta^2)}{z^2 - 2J^2(1+\delta^2) + D_{\mathrm{I}}(z)}$
    (smooth even as $|\delta| \to 1$), and $y_{\mathrm{II}}(z) = 1 / y_{\mathrm{I}}(z)$ on the second sheet.
    """
    if sheet not in (1, 2):
        raise ValueError(f"sheet must be 1 or 2, got {sheet}.")
    z_c = jnp.asarray(z, dtype=jnp.complex128)
    J_f = jnp.asarray(J, dtype=jnp.float64)
    d_f = jnp.asarray(delta, dtype=jnp.float64)
    D_I = ssh_branch_sqrt(z_c, J=J_f, delta=d_f)
    b = z_c**2 - 2.0 * (J_f**2) * (1.0 + d_f**2)
    # Pick cancellation-free branch of (b - D_I) / (2 J^2 (1 - d^2)) = 2 J^2 (1 - d^2) / (b + D_I)
    num_small = 2.0 * (J_f**2) * (1.0 - d_f**2)
    use_rat = jnp.abs(b + D_I) >= jnp.abs(b - D_I)
    y1_rat = num_small / jnp.where(use_rat, b + D_I, 1.0)
    y1_dir = (b - D_I) / jnp.where(num_small != 0.0, num_small, 1.0)
    y1 = jnp.where(use_rat, y1_rat, jnp.where(num_small != 0.0, y1_dir, 0.0 + 0.0j))
    if sheet == 1:
        return y1
    return 1.0 / y1


def ssh_greens_aa(
    z: Array | complex,
    x: Array | int,
    J: Array | float = 1.0,
    delta: Array | float = 0.2,
    *,
    sheet: int = 1,
) -> Array:
    r"""Same-sublattice SSH bath Green's function $G_{AA}(z, x) = G_{BB}(z, x) = \langle A, 0 | (z - H_B)^{-1} | A, x \rangle$."""
    z_c = jnp.asarray(z, dtype=jnp.complex128)
    D = ssh_branch_sqrt(z_c, J=J, delta=delta)
    y = ssh_decay_root(z_c, J=J, delta=delta, sheet=sheet)
    sgn = 1.0 if sheet == 1 else -1.0
    return sgn * (z_c * (y ** jnp.abs(jnp.asarray(x)))) / D


def ssh_greens_ab(
    z: Array | complex,
    x: Array | int,
    J: Array | float = 1.0,
    delta: Array | float = 0.2,
    *,
    sheet: int = 1,
) -> Array:
    r"""Cross-sublattice SSH bath Green's function $G_{AB}(z, x) = \langle A, 0 | (z - H_B)^{-1} | B, x \rangle$."""
    z_c = jnp.asarray(z, dtype=jnp.complex128)
    J_f = jnp.asarray(J, dtype=jnp.float64)
    d_f = jnp.asarray(delta, dtype=jnp.float64)
    x_arr = jnp.asarray(x)
    D = ssh_branch_sqrt(z_c, J=J_f, delta=d_f)
    y = ssh_decay_root(z_c, J=J_f, delta=d_f, sheet=sheet)
    F_x = (1.0 + d_f) * (y ** jnp.abs(x_arr)) + (1.0 - d_f) * (y ** jnp.abs(x_arr + 1))
    sgn = -1.0 if sheet == 1 else 1.0
    return sgn * (J_f * F_x) / D


def ssh_greens_ba(
    z: Array | complex,
    x: Array | int,
    J: Array | float = 1.0,
    delta: Array | float = 0.2,
    *,
    sheet: int = 1,
) -> Array:
    r"""Cross-sublattice SSH bath Green's function $G_{BA}(z, x) = \langle B, 0 | (z - H_B)^{-1} | A, x \rangle = G_{AB}(z, -x)$."""
    return ssh_greens_ab(z, -jnp.asarray(x), J=J, delta=delta, sheet=sheet)


def self_energy_aa(
    z: Array | complex,
    x: Array | int = 0,
    J: Array | float = 1.0,
    delta: Array | float = 0.2,
    g: Array | float = 0.4,
    *,
    sheet: int = 1,
) -> Array:
    r"""Same-sublattice collective self-energy $\Sigma^{AA/BB}_{mn}(z) = g^2 G_{AA}(z, x_{mn})$."""
    return (jnp.asarray(g, dtype=jnp.float64) ** 2) * ssh_greens_aa(z, x, J=J, delta=delta, sheet=sheet)


def self_energy_ab(
    z: Array | complex,
    x: Array | int = 0,
    J: Array | float = 1.0,
    delta: Array | float = 0.2,
    g: Array | float = 0.4,
    *,
    sheet: int = 1,
) -> Array:
    r"""Cross-sublattice collective self-energy $\Sigma^{AB}_{mn}(z) = g^2 G_{AB}(z, x_{mn})$."""
    return (jnp.asarray(g, dtype=jnp.float64) ** 2) * ssh_greens_ab(z, x, J=J, delta=delta, sheet=sheet)


def self_energy_single(
    z: Array | complex,
    J: Array | float = 1.0,
    delta: Array | float = 0.2,
    g: Array | float = 0.4,
    *,
    sheet: int = 1,
) -> Array:
    r"""Single-emitter self-energy $\Sigma_e(z) = \pm g^2 z / D_{\mathrm{I}}(z)$ on sheet 1 (`+`) or 2 (`-`)."""
    if sheet not in (1, 2):
        raise ValueError(f"sheet must be 1 or 2, got {sheet}.")
    z_c = jnp.asarray(z, dtype=jnp.complex128)
    D_I = ssh_branch_sqrt(z_c, J=J, delta=delta)
    sgn = 1.0 if sheet == 1 else -1.0
    return sgn * (jnp.asarray(g, dtype=jnp.float64) ** 2) * z_c / D_I


def self_energy_single_deriv(
    z: Array | complex,
    J: Array | float = 1.0,
    delta: Array | float = 0.2,
    g: Array | float = 0.4,
    *,
    sheet: int = 1,
) -> Array:
    r"""Exact analytic derivative $\Sigma_e'(z) = \pm g^2 (16 J^4 \delta^2 - z^4) / D_{\mathrm{I}}(z)^3$."""
    if sheet not in (1, 2):
        raise ValueError(f"sheet must be 1 or 2, got {sheet}.")
    z_c = jnp.asarray(z, dtype=jnp.complex128)
    J_f = jnp.asarray(J, dtype=jnp.float64)
    d_f = jnp.asarray(delta, dtype=jnp.float64)
    D_I = ssh_branch_sqrt(z_c, J=J_f, delta=d_f)
    sgn = 1.0 if sheet == 1 else -1.0
    return sgn * (jnp.asarray(g, dtype=jnp.float64) ** 2) * (16.0 * (J_f**4) * (d_f**2) - z_c**4) / (D_I**3)


def self_energy_two_qe(
    z: Array | complex,
    x12: Array | int,
    J: Array | float = 1.0,
    delta: Array | float = 0.2,
    g: Array | float = 0.4,
    *,
    config: str = "AB",
    sector: str = "+",
    sheet: int = 1,
) -> Array:
    r"""Symmetric/antisymmetric two-emitter self-energy $\Sigma_{\pm}^{\alpha\beta}(z) = \Sigma_e(z) \pm \Sigma_{12}^{\alpha\beta}(z)$."""
    if sector not in ("+", "-"):
        raise ValueError(f"sector must be '+' or '-', got {sector!r}.")
    s_e = self_energy_single(z, J=J, delta=delta, g=g, sheet=sheet)
    if config in ("AA", "BB"):
        s_12 = self_energy_aa(z, x12, J=J, delta=delta, g=g, sheet=sheet)
    elif config == "AB":
        s_12 = self_energy_ab(z, x12, J=J, delta=delta, g=g, sheet=sheet)
    elif config == "BA":
        s_12 = self_energy_ab(z, -jnp.asarray(x12), J=J, delta=delta, g=g, sheet=sheet)
    else:
        raise ValueError(f"Unknown config {config!r}; expected 'AA', 'BB', 'AB', or 'BA'.")
    return s_e + s_12 if sector == "+" else s_e - s_12


def markov_decay_rate_single(
    Delta: Array | float,
    J: Array | float = 1.0,
    delta: Array | float = 0.2,
    g: Array | float = 0.4,
) -> Array:
    r"""Markovian single-emitter decay rate $\Gamma_e(\Delta) = -2\,\mathrm{Im}\,\Sigma_e(\Delta + i0^+)$."""
    D_arr = jnp.asarray(Delta, dtype=jnp.float64)
    J_f = abs(jnp.asarray(J, dtype=jnp.float64))
    ad = jnp.abs(jnp.asarray(delta, dtype=jnp.float64))
    in_band = (jnp.abs(D_arr) > 2.0 * ad * J_f) & (jnp.abs(D_arr) < 2.0 * J_f)
    poly = 4.0 * (J_f**2) * (1.0 + ad**2) * (D_arr**2) - D_arr**4 - 16.0 * (J_f**4) * (ad**2)
    safe_poly = jnp.where(in_band & (poly > 0.0), poly, 1.0)
    rate = 2.0 * (jnp.asarray(g, dtype=jnp.float64) ** 2) * jnp.abs(D_arr) / jnp.sqrt(safe_poly)
    return jnp.where(in_band & (poly > 0.0), rate, 0.0)


def markov_coupling_ab(
    x12: int,
    Delta: float,
    J: float = 1.0,
    delta: float = 0.2,
    g: float = 0.4,
    *,
    eta: float = 1e-13,
) -> tuple[float, float]:
    r"""Born–Markov coherent exchange $J_{12}^{AB}(\Delta)$ and collective decay $\Gamma_{12}^{AB}(\Delta)$."""
    sig = complex(self_energy_ab(complex(Delta, eta), x12, J=J, delta=delta, g=g, sheet=1))
    return float(sig.real), float(-2.0 * sig.imag)


def markov_dipolar_midgap(
    x12: Array | int,
    J: Array | float = 1.0,
    delta: Array | float = 0.2,
    g: Array | float = 0.4,
) -> Array:
    r"""Closed-form directional mid-gap coupling $J_{12}^{AB}(\Delta = 0)$ (Eq. 15 of `1811.04390v2`).

    With $r = (1 - |\delta|) / (1 + |\delta|)$ the coupling is
    $\frac{g^2}{J(1 + |\delta|)} (-r)^{x_{12}}$ for $\delta > 0$, $x_{12} \ge 0$,
    $\frac{g^2}{J(1 + |\delta|)} (-r)^{-x_{12} - 1}$ for $\delta < 0$, $x_{12} \le -1$,
    and zero otherwise.
    """
    x = jnp.asarray(x12, dtype=jnp.int32)
    d = jnp.asarray(delta, dtype=jnp.float64)
    ad = jnp.abs(d)
    hops = jnp.where(d > 0.0, x, -x - 1)
    amplitude = jnp.asarray(g, dtype=jnp.float64) ** 2 / (jnp.asarray(J, dtype=jnp.float64) * (1.0 + ad))
    return jnp.where(hops >= 0, amplitude * (-(1.0 - ad) / (1.0 + ad)) ** jnp.maximum(hops, 0), 0.0)


# ---------------------------------------------------------------------------
# Exact single- and two-emitter bound states & contour decomposition
# ---------------------------------------------------------------------------


def _gap_roots(self_energy, Delta, J, delta, g, *, xtol: float, edge_eps: float) -> Array:
    r"""Roots of $E - \Delta - \mathrm{Re}\,\Sigma(E)$ in the lower, middle, and upper gaps.

    Returns a `(3,)` array with `NaN` in every gap without a sign change. The
    residual is increasing on each gap, so a gap holds at most one root, and
    $|E| \le \max(|\Delta|, 2J) + 2|g|$ bounds the outer roots. Compatible with
    `jax.jit` and `jax.vmap`.
    """
    Delta = jnp.asarray(Delta, dtype=jnp.float64)
    e_out = 2.0 * jnp.abs(jnp.asarray(J, dtype=jnp.float64))
    e_in = jnp.abs(jnp.asarray(delta, dtype=jnp.float64)) * e_out
    reach = jnp.maximum(jnp.abs(Delta), e_out) + 2.0 * jnp.abs(jnp.asarray(g, dtype=jnp.float64)) + 1.0

    def residual(E):
        return E - Delta - jnp.real(self_energy(E))

    brackets = ((-reach, -e_out - edge_eps), (-e_in + edge_eps, e_in - edge_eps), (e_out + edge_eps, reach))
    return jnp.stack([bracketed(residual, lo, hi, xtol=xtol, max_steps=200)[0] for lo, hi in brackets])


def solve_single_qe_bound_states(
    Delta: Array | float,
    J: Array | float = 1.0,
    delta: Array | float = 0.2,
    g: Array | float = 0.4,
    *,
    xtol: float = 1e-13,
) -> tuple[Array, Array]:
    r"""Find the three real bound-state energies and residues of a single QE.

    Solves $E_{\mathrm{BS}} - \Delta - \Sigma_e^{\mathrm{I}}(E_{\mathrm{BS}}) = 0$
    in the gaps $(-\infty, -2J)$, $(-2|\delta|J, 2|\delta|J)$, and $(2J, +\infty)$
    with `gaussianx.solvers.bracketed`. The self-energy diverges at all four band
    edges, so each gap always holds one root.

    Returns
    -------
    tuple[Array, Array]
        `(energies, residues)` of shape `(3,)` ordered `(lower, middle, upper)`,
        with $R = [1 - \Sigma_e'(E_{\mathrm{BS}})]^{-1}$.
    """
    energies = _gap_roots(
        lambda E: self_energy_single(E, J=J, delta=delta, g=g), Delta, J, delta, g, xtol=xtol, edge_eps=1e-12
    )
    residues = jnp.real(1.0 / (1.0 - self_energy_single_deriv(energies, J=J, delta=delta, g=g)))
    return energies, residues


def single_qe_bound_state_wavefunction(
    E_bs: float,
    j_cells: Sequence[int] | np.ndarray,
    J: float = 1.0,
    delta: float = 0.2,
    g: float = 0.4,
    *,
    sublattice: str = "A",
) -> SingleQEBoundState:
    r"""Exact normalized bound-state wavefunction $(C_e, C_{j,a}, C_{j,b})$ at energy $E_{\mathrm{BS}}$.

    For a QE at unit cell $j = 0$ coupled to sublattice $A$ (or $B$), evaluates
    $C_{j,\alpha} = g\,C_e\,G_{\alpha\beta}(E_{\mathrm{BS}}, j)$ with exact
    normalization $|C_e|^2 = [1 - \Sigma_e'(E_{\mathrm{BS}})]^{-1}$. At $E_{\mathrm{BS}} = 0$,
    $C_{j,a} \equiv 0$ identically (for an $A$-coupled QE) and $C_{j,b}$ localizes
    strictly on $j \ge 0$ ($\delta > 0$) or $j < 0$ ($\delta < 0$).
    """
    if sublattice not in ("A", "B"):
        raise ValueError(f"sublattice must be 'A' or 'B', got {sublattice!r}.")
    js = np.asarray(j_cells, dtype=np.int64)
    residue = float(np.real(1.0 / (1.0 - self_energy_single_deriv(E_bs, J=J, delta=delta, g=g, sheet=1))))
    c_e = math.sqrt(max(residue, 0.0))
    y_in = complex(ssh_decay_root(E_bs, J=J, delta=delta, sheet=1))
    inv_len = float(-math.log(max(abs(y_in), 1e-300)))

    if sublattice == "A":
        # From (E - H_B) C_bath = g C_e |A, 0>:
        # C_{j,a} = g C_e <A, j | (E - H_B)^{-1} | A, 0> = g C_e G_{AA}(E, j)
        # C_{j,b} = g C_e <B, j | (E - H_B)^{-1} | A, 0> = g C_e G_{BA}(E, -j) = g C_e G_{AB}(E, j)
        ca = np.asarray(g * c_e * ssh_greens_aa(E_bs, js, J=J, delta=delta, sheet=1), dtype=np.complex128)
        cb = np.asarray(g * c_e * ssh_greens_ab(E_bs, js, J=J, delta=delta, sheet=1), dtype=np.complex128)
    else:
        ca = np.asarray(g * c_e * ssh_greens_ba(E_bs, js, J=J, delta=delta, sheet=1), dtype=np.complex128)
        cb = np.asarray(g * c_e * ssh_greens_aa(E_bs, js, J=J, delta=delta, sheet=1), dtype=np.complex128)

    # Real gauge: bound states are strictly real for real J, delta, g
    return SingleQEBoundState(
        energy=float(E_bs),
        residue=residue,
        inv_length=inv_len,
        C_e=c_e,
        C_a=np.real(ca).astype(np.float64),
        C_b=np.real(cb).astype(np.float64),
        j_cells=js,
    )


def single_qe_contour_decomposition(
    Delta: float,
    J: float = 1.0,
    delta: float = 0.2,
    g: float = 0.4,
    *,
    t: float = 0.0,
    n_quad: int = 192,
    quad_scale: float = 1.5,
) -> ContourDecomposition:
    r"""Exact complex-plane contour decomposition of $C_e(t)$ (SM Secs. S1–S2 of `1811.04390`).

    Decomposes the retarded Green-function Fourier integral into:

    - Three real first-sheet bound-state poles $z_{\mathrm{BS}}$ outside the bands,
    - Complex second-sheet unstable poles $z_{\mathrm{UP}}$ with $\mathrm{Im}(z_{\mathrm{UP}}) < 0$
      and $\mathrm{Re}(z_{\mathrm{UP}}) \in (-2J, -2|\delta|J) \cup (2|\delta|J, 2J)$,
    - Four vertical branch-cut detour integrals at $x_j \in \{-2J, -2|\delta|J, +2|\delta|J, +2J\}$,
      evaluated with `gaussianx.quadrature.QuadratureGrid.gauss_legendre` under the
      square-root-desingularizing substitution $y = [L u / (1 - u)]^2$.

    The $t = 0$ sum rule $C_e(0) = 1$ measures the quadrature error; raise `n_quad`
    when a second-sheet pole lies within about $0.02J$ of a detour.
    """
    J_f = abs(float(J))
    ad = abs(float(delta))
    g_f = float(g)

    # 1. Exact real bound states on Sheet I
    bs_poles, bs_residues = map(np.asarray, solve_single_qe_bound_states(Delta, J=J_f, delta=delta, g=g_f))

    # 2. All complex roots of (z - Delta)^2 (z^4 - 4 J^2(1+d^2) z^2 + 16 J^4 d^2) - g^4 z^2 = 0
    p1 = np.poly1d([1.0, -2.0 * Delta, Delta**2])
    p2 = np.poly1d([1.0, 0.0, -4.0 * (J_f**2) * (1.0 + ad**2), 0.0, 16.0 * (J_f**4) * (ad**2)])
    poly = p1 * p2 - np.poly1d([g_f**4, 0.0, 0.0])
    roots = np.roots(poly)

    up_list: list[complex] = []
    for r in roots:
        if r.imag >= -1e-9:
            continue
        in_strip = (-2.0 * J_f < r.real < -2.0 * ad * J_f) or (2.0 * ad * J_f < r.real < 2.0 * J_f)
        if not in_strip:
            continue
        s2 = complex(self_energy_single(r, J=J_f, delta=delta, g=g_f, sheet=2))
        if abs(r - Delta - s2) < 1e-6:
            # Polish complex root with gaussianx.solvers.newton in R^2
            def pole_eq_r2(xy):
                zc = xy[0] + 1j * xy[1]
                val = zc - Delta - self_energy_single(zc, J=J_f, delta=delta, g=g_f, sheet=2)
                return jnp.array([jnp.real(val), jnp.imag(val)])

            xy_sol, _, res_norm = newton(
                pole_eq_r2,
                jnp.array([r.real, r.imag], dtype=jnp.float64),
                atol=1e-13,
                max_steps=30,
            )
            r_pol = complex(float(xy_sol[0]), float(xy_sol[1])) if float(res_norm) < 1e-11 else complex(r)
            if (-2.0 * J_f < r_pol.real < -2.0 * ad * J_f) or (2.0 * ad * J_f < r_pol.real < 2.0 * J_f):
                up_list.append(r_pol)

    up_poles = np.array(up_list, dtype=np.complex128)
    up_residues = np.array(
        [
            complex(1.0 / (1.0 - self_energy_single_deriv(z, J=J_f, delta=delta, g=g_f, sheet=2)))
            for z in up_poles
        ],
        dtype=np.complex128,
    )

    # 3. Four vertical branch-cut detours with y = s^2, s = L u / (1 - u)
    # Composite grid resolves both small-y band-edge physics and sharp peaks near unstable poles.
    gl = QuadratureGrid.composite_gauss_legendre(
        [0.0, 0.08, 0.35, 0.75, 1.0],
        [max(n_quad // 4, 24)] * 4,
    )
    u = gl.nodes
    w = gl.weights
    s = quad_scale * u / (1.0 - u)
    ds_du = quad_scale / ((1.0 - u) ** 2)
    y = s**2
    dy_du = 2.0 * s * ds_du

    edges = np.array([-2.0 * J_f, -2.0 * ad * J_f, 2.0 * ad * J_f, 2.0 * J_f], dtype=np.float64)
    signs = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float64)
    bc_contribs = np.zeros(4, dtype=np.complex128)
    for idx, (xj, sgn) in enumerate(zip(edges, signs, strict=True)):
        z_ray = xj - 1j * y
        s1 = np.asarray(self_energy_single(z_ray, J=J_f, delta=delta, g=g_f, sheet=1))
        g1 = 1.0 / (z_ray - Delta - s1)
        g2 = 1.0 / (z_ray - Delta + s1)
        integrand = (g1 - g2) * np.exp(-1j * z_ray * t)
        bc_contribs[idx] = (sgn / (2.0 * math.pi)) * np.sum(w * dy_du * integrand)

    bs_contribs = bs_residues * np.exp(-1j * bs_poles * t)
    up_contribs = up_residues * np.exp(-1j * up_poles * t) if up_poles.size else np.zeros(0, dtype=np.complex128)
    c_e_val = complex(np.sum(bs_contribs) + np.sum(up_contribs) + np.sum(bc_contribs))

    return ContourDecomposition(
        t=float(t),
        C_e=c_e_val,
        bs_poles=bs_poles,
        bs_residues=bs_residues,
        bs_contributions=bs_contribs,
        up_poles=up_poles,
        up_residues=up_residues,
        up_contributions=up_contribs,
        bc_edges=edges,
        bc_contributions=bc_contribs,
    )


def asymptotic_band_edge_decay(
    t: Array | float,
    x0: float = -2.0,
    delta: float = 0.5,
    g: float = 0.2,
    J: float = 1.0,
) -> Array:
    r"""Leading long-time branch-cut envelope $|K_0(t)|^2$ for an emitter at a band edge $\Delta = x_0$.

    Expanding the detour integrand of SM Sec. S2 around the edge gives

    $$
    |K_0(t)|^2 = \frac{|2 J^2(1 + \delta^2) - x_0^2|}{\pi |x_0|\, g^4}\, t^{-3}.
    $$

    The printed prefactor $1/\sqrt{\pi g^2}$ of the SM follows from the preceding
    line of the same equation only as $1/(\sqrt{\pi}\, g^2)$, which is used here.
    """
    t_arr = jnp.asarray(t, dtype=jnp.float64)
    num = abs(2.0 * float(J) ** 2 * (1.0 + float(delta) ** 2) - float(x0) ** 2)
    return num / (math.pi * abs(float(x0)) * float(g) ** 4) * t_arr**-3


def two_qe_critical_detunings(
    x12: int,
    J: float = 1.0,
    delta: float = 0.5,
    g: float = 0.8,
) -> tuple[float, float]:
    r"""Critical detunings $(\Delta_c^{\mathrm{out}}, \Delta_c^{\mathrm{mid}})$ for symmetric two-QE $AB$ bound states (SM Eqs. S18–S19 of `1811.04390v2`)."""
    J_f = float(J)
    d = float(delta)
    g2 = float(g) ** 2
    denom = 2.0 * J_f * (1.0 - d**2)
    delta_out = 2.0 * J_f - g2 * (2 * x12 + 1.0 - d) / denom
    alt = 1.0 if (abs(int(x12)) % 2 == 0) else -1.0
    delta_mid = alt * (2.0 * d * J_f + g2 * ((2 * x12 + 1) * d - 1.0) / denom)
    return float(delta_out), float(delta_mid)


def solve_two_qe_bound_states(
    Delta: Array | float,
    x12: Array | int,
    J: Array | float = 1.0,
    delta: Array | float = 0.5,
    g: Array | float = 0.8,
    *,
    config: str = "AB",
    sector: str = "+",
    xtol: float = 1e-13,
) -> Array:
    r"""Symmetric (`+`) or antisymmetric (`-`) two-QE bound-state energies in the three gaps.

    Returns a `(3,)` array `(E_lower, E_middle, E_upper)` with `NaN` in a gap whose
    bound state has merged into a band, which happens beyond the critical
    detunings $\Delta_c^{\mathrm{out}}$ and $\Delta_c^{\mathrm{mid}}$ where the
    divergences of $\Sigma_e$ and $\Sigma_{12}$ cancel at a band edge.
    """
    return _gap_roots(
        lambda E: self_energy_two_qe(E, x12, J=J, delta=delta, g=g, config=config, sector=sector),
        Delta,
        J,
        delta,
        g,
        xtol=xtol,
        edge_eps=1e-10,
    )


def exact_dipolar_coupling_midgap(
    x12: Array | int,
    J: Array | float = 1.0,
    delta: Array | float = 0.2,
    g: Array | float = 0.4,
    *,
    xtol: float = 1e-13,
) -> Array:
    r"""Non-Markovian mid-gap coupling $|J_{12}^{AB}| = \frac{1}{2}|E_{\mathrm{BS},+} - E_{\mathrm{BS},-}|$ at $\Delta = 0$.

    Half the splitting of the symmetric and antisymmetric middle bound states.
    It is `NaN` when either state does not exist, which for $\delta\,x_{12} > 0$
    happens once the gap $4|\delta|J$ is small compared with $g^2/J$.
    """
    e_sym, e_anti = [
        solve_two_qe_bound_states(0.0, x12, J=J, delta=delta, g=g, sector=sector, xtol=xtol)[1] for sector in "+-"
    ]
    return 0.5 * jnp.abs(e_sym - e_anti)


# ---------------------------------------------------------------------------
# Finite-chain single-excitation Hamiltonian, dynamics, disorder & edge states
# ---------------------------------------------------------------------------


def build_ssh_bath_hamiltonian(
    n_cells: int,
    J: float = 1.0,
    delta: float = 0.2,
    *,
    periodic: bool = False,
    eps_a: np.ndarray | float = 0.0,
    eps_b: np.ndarray | float = 0.0,
    eps_1: np.ndarray | float = 0.0,
    eps_2: np.ndarray | float = 0.0,
) -> Array:
    r"""Build the $2N \times 2N$ single-excitation SSH bath Hamiltonian in $(A_0, B_0, \dots, A_{N-1}, B_{N-1})$ order.

    The disorder terms are $\epsilon_{a,j} a_j^\dagger a_j + \epsilon_{b,j} b_j^\dagger b_j$ (diagonal) and
    $\epsilon_{1,j} b_j^\dagger a_j + \epsilon_{2,j} a_{j+1}^\dagger b_j + \mathrm{H.c.}$ (off-diagonal).
    Each is a scalar or an array of shape `(..., N)`; leading axes are broadcast
    into a batch of Hamiltonians of shape `(..., 2N, 2N)`.
    """
    N = int(n_cells)
    eps = np.broadcast_arrays(*(np.atleast_1d(np.asarray(e, dtype=np.float64)) for e in (eps_a, eps_b, eps_1, eps_2)))
    eps_a, eps_b, eps_1, eps_2 = (np.broadcast_to(e, e.shape[:-1] + (N,)) for e in eps)
    H = np.zeros(eps_a.shape[:-1] + (2 * N, 2 * N), dtype=np.float64)
    a = 2 * np.arange(N)
    b = a + 1
    H[..., a, a] = eps_a
    H[..., b, b] = eps_b
    H[..., a, b] = H[..., b, a] = -float(J) * (1.0 + float(delta)) + eps_1
    n_inter = N if periodic else N - 1
    b, a_next = b[:n_inter], (a[:n_inter] + 2) % (2 * N)
    H[..., b, a_next] = H[..., a_next, b] = -float(J) * (1.0 - float(delta)) + eps_2[..., :n_inter]
    return jnp.asarray(H)


def build_ssh_single_excitation_hamiltonian(
    n_cells: int,
    J: float,
    delta: float,
    emitters: Sequence[tuple[int, int, float, float]],
    *,
    periodic: bool = False,
    eps_a: np.ndarray | float = 0.0,
    eps_b: np.ndarray | float = 0.0,
    eps_1: np.ndarray | float = 0.0,
    eps_2: np.ndarray | float = 0.0,
) -> Array:
    r"""Build the $(N_e + 2N) \times (N_e + 2N)$ single-excitation QE + SSH bath Hamiltonian.

    Parameters
    ----------
    n_cells : int
        Number of SSH unit cells $N$.
    J, delta : float
        Bath hopping and dimerization parameters.
    emitters : sequence of (cell, sublattice, Delta, g)
        Each entry specifies an emitter coupled to unit cell `cell` ($0 \le j < N$),
        sublattice `0` ($A$) or `1` ($B$), detuning `Delta`, and coupling `g`.
    periodic : bool, optional
        If `True`, uses periodic boundary conditions on the SSH bath; otherwise open.
    eps_a, eps_b, eps_1, eps_2 : np.ndarray or float, optional
        Bath disorder as in `build_ssh_bath_hamiltonian`, batched over leading axes.

    Returns
    -------
    Array
        Hermitian matrix (or batch) in basis $[e_0, \dots, e_{N_e-1}, A_0, B_0, \dots, A_{N-1}, B_{N-1}]$.
    """
    n_e = len(emitters)
    N = int(n_cells)
    H_bath = np.asarray(
        build_ssh_bath_hamiltonian(
            N, J=J, delta=delta, periodic=periodic, eps_a=eps_a, eps_b=eps_b, eps_1=eps_1, eps_2=eps_2
        )
    )
    H = np.zeros(H_bath.shape[:-2] + (n_e + 2 * N,) * 2, dtype=np.float64)
    H[..., n_e:, n_e:] = H_bath
    for idx, (cell, sub, Delta_m, g_m) in enumerate(emitters):
        if not (0 <= int(cell) < N) or int(sub) not in (0, 1):
            raise ValueError(f"Invalid emitter site (cell={cell}, sub={sub}) for n_cells={N}.")
        bath_idx = n_e + 2 * int(cell) + int(sub)
        H[..., idx, idx] = float(Delta_m)
        H[..., idx, bath_idx] = H[..., bath_idx, idx] = float(g_m)
    return jnp.asarray(H)


def evolve_single_excitation(H: Array, psi0: Array, times: Array | Sequence[float]) -> Array:
    r"""Exact unitary time evolution $|\psi(t)\rangle = e^{-iHt}|\psi(0)\rangle$ across `times` via eigendecomposition."""
    H_herm = 0.5 * (jnp.asarray(H) + jnp.asarray(H).conj().T)
    evals, evecs = jnp.linalg.eigh(H_herm)
    coeffs = evecs.conj().T @ jnp.asarray(psi0, dtype=jnp.complex128)
    ts = jnp.asarray(times, dtype=jnp.float64)
    phases = jnp.exp(-1j * ts[:, None] * evals[None, :])
    return (phases * coeffs[None, :]) @ evecs.T


def evolve_single_excitation_expm(
    H: Array,
    psi0: Array,
    dt: float,
    *,
    method: str = "expm",
    krylov_m: int = 25,
) -> Array:
    r"""Single-step unitary propagation $e^{-i H\,\mathrm{d}t}|\psi_0\rangle$ via `jax.scipy.linalg.expm` or `geometry.krylov`."""
    H_arr = jnp.asarray(H, dtype=jnp.complex128)
    v0 = jnp.asarray(psi0, dtype=jnp.complex128)
    if method == "expm":
        return jlinalg.expm(-1j * float(dt) * H_arr) @ v0
    if method == "krylov":
        return krylov_expm_multiply(lambda v: H_arr @ v, v0, dt, m=krylov_m, imag=True, reorth=True)
    raise ValueError(f"Unknown method {method!r}; expected 'expm' or 'krylov'.")


def disorder_bound_state_inv_length(
    H: Array,
    qe_cell: int,
    *,
    one_sided: bool = False,
    fit_radius: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Energy and inverse localization length of the single-QE bound state of (a batch of) disordered chains.

    The bound state is the eigenstate with the largest emitter weight $|C_e|^2$ of
    a one-emitter Hamiltonian from `build_ssh_single_excitation_hamiltonian`. With
    $p_j = C_{j,a}^2 + C_{j,b}^2$ the unit-cell probability, $1/\lambda_{\mathrm{BS}}$
    is minus the least-squares slope of $\frac{1}{2}\ln p_j$ against the distance
    $|j - j_{\mathrm{QE}}| \le$ `fit_radius`, over both sides of the emitter or, for
    `one_sided=True` (chiral mid-gap state), over the side carrying more weight.

    Returns `(E_bs, 1 / lambda_bs)` with the batch shape of `H`.
    """
    evals, evecs = np.linalg.eigh(np.asarray(H, dtype=np.float64))
    idx = np.argmax(np.abs(evecs[..., 0, :]), axis=-1)[..., None]
    e_bs = np.take_along_axis(evals, idx, axis=-1)[..., 0]
    vec = np.take_along_axis(evecs, idx[..., None, :], axis=-1)[..., 0]
    p_cell = vec[..., 1::2] ** 2 + vec[..., 2::2] ** 2
    c0 = int(qe_cell)
    r_max = min(int(fit_radius), c0, p_cell.shape[-1] - 1 - c0)
    dist = np.arange(r_max + 1)
    right, left = p_cell[..., c0 + dist], p_cell[..., c0 - dist]
    if one_sided:
        heavier_right = right[..., 1:].sum(-1) >= left[..., 1:].sum(-1)
        probs = np.where(heavier_right[..., None], right, left)
    else:
        dist, probs = np.concatenate([dist[:0:-1], dist]), np.concatenate([left[..., :0:-1], right], axis=-1)
    log_amp = 0.5 * np.log(np.maximum(probs, 1e-300)).reshape(-1, dist.size)
    slope = np.polyfit(dist, log_amp.T, 1)[0].reshape(e_bs.shape)
    return e_bs, -slope


def extended_edge_green_poles_1qe(
    n_cells: int,
    J: float,
    delta: float,
    g: float,
    qe_cell: int,
    qe_sub: int = 1,
) -> tuple[float, float, float]:
    r"""Solve SM Eq. (S22) for the edge-dressed oscillation frequency $\tilde{\omega}_0$ of a single QE in an OBC topological bath.

    Returns `(epsilon, g_tilde, omega_0_tilde)` where $\epsilon$ is the bare OBC edge-state
    splitting, $\tilde{g} = g |\langle \mathrm{ES}_+ | c_{x_1}^\dagger | \mathrm{vac}\rangle|$,
    and $\tilde{\omega}_0 > 0$ solves $(z - \Sigma_e(z))(z^2 - \epsilon^2) - 2\tilde{g}^2 z = 0$.
    """
    H_bath = np.asarray(build_ssh_bath_hamiltonian(n_cells, J=J, delta=delta, periodic=False))
    evals, evecs = np.linalg.eigh(H_bath)
    es_idx = np.argsort(np.abs(evals))[:2]
    eps = float(abs(evals[es_idx[0]]))
    site_idx = 2 * int(qe_cell) + int(qe_sub)
    g_tilde = float(g * abs(evecs[site_idx, es_idx[0]]))

    def eq_s22(z):
        se = jnp.real(self_energy_single(z, J=J, delta=delta, g=g, sheet=1))
        return (z - se) * (z**2 - eps**2) - 2.0 * (g_tilde**2) * z

    hi = min(abs(float(delta)) * abs(float(J)), max(10.0 * math.hypot(eps, math.sqrt(2.0) * g_tilde), 1e-4))
    lo = max(eps * 0.5, 1e-14)
    w0, _, _ = bracketed(eq_s22, lo, hi, xtol=1e-15, max_steps=200)
    return eps, g_tilde, float(w0)


def extended_edge_green_poles_2qe(
    n_cells: int,
    J: float,
    delta: float,
    g: float,
    x1: int,
    x2: int,
) -> tuple[float, float, float, float]:
    r"""Solve SM Eq. (S26) for the mid-gap poles $(z_-, z_+)$ of $G_+(z)$ for two $AB$-coupled QEs in an OBC topological bath.

    Returns `(epsilon, g_tilde, z_minus, z_plus)` with $z_- < 0 < z_+$.
    """
    H_bath = np.asarray(build_ssh_bath_hamiltonian(n_cells, J=J, delta=delta, periodic=False))
    evals, evecs = np.linalg.eigh(H_bath)
    es_idx = np.argsort(np.abs(evals))[:2]
    eps = float(abs(evals[es_idx[0]]))
    g_tilde = float(g * abs(evecs[2 * int(x1), es_idx[0]]))
    x12 = int(x2) - int(x1)
    edge = 2.0 * abs(float(delta)) * abs(float(J)) - 1e-8

    def eq_s25(z):
        sp = jnp.real(self_energy_two_qe(z, x12, J=J, delta=delta, g=g, config="AB", sector="+", sheet=1))
        return (z - sp) * (z + eps) - 2.0 * (g_tilde**2)

    z_neg, _, _ = bracketed(eq_s25, -edge, -1e-10, xtol=1e-14, max_steps=200)
    z_pos, _, _ = bracketed(eq_s25, 1e-10, edge, xtol=1e-14, max_steps=200)
    return eps, g_tilde, float(z_neg), float(z_pos)


# ---------------------------------------------------------------------------
# Effective topological dipolar spin-chain Hamiltonian & exact U(1) solver
# ---------------------------------------------------------------------------


def _chiral_bonds(n_cells: int, delta_sign: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sites `(a, b)` and hop count `d` of every coupled pair `A_m`, `B_n` in `(A_0, B_0, ...)` order."""
    m, n = np.meshgrid(np.arange(int(n_cells)), np.arange(int(n_cells)), indexing="ij")
    d = n - m if delta_sign >= 0 else m - n - 1
    keep = d >= 0
    return 2 * m[keep], 2 * n[keep] + 1, d[keep]


def _chiral_bond_weights(d: np.ndarray, xi: float, J0: float) -> np.ndarray:
    """Couplings `J0 (-1)^d exp(-d / xi)`, with only `d = 0` surviving at `xi = 0`."""
    decay = np.exp(-d / float(xi)) if float(xi) > 0.0 else (d == 0).astype(np.float64)
    return float(J0) * (-1.0) ** d * decay


def chiral_spin_couplings(
    n_cells: int,
    xi: float,
    *,
    J0: float = 1.0,
    delta_sign: int = 1,
) -> Array:
    r"""Build the symmetric $N_e \times N_e$ chiral dipolar XY coupling matrix $J_{ij}$ at $\Delta = 0$ (Eq. 16).

    Sites are ordered $(A_0, B_0, A_1, B_1, \dots, A_{N-1}, B_{N-1})$ with $N_e = 2N$.
    For `delta_sign > 0`, $A_m$ couples to $B_n$ for all $n \ge m$ with
    $J_{m,A; n,B} = J_0 (-1)^{n - m} e^{-(n - m)/\xi}$.
    For `delta_sign < 0`, $A_m$ couples to $B_n$ for all $n < m$ (leaving edge
    spins $A_0$ and $B_{N-1}$ uncoupled) with $J_{m,A; n,B} = J_0 (-1)^{m - n - 1} e^{-(m - n - 1)/\xi}$.
    """
    a, b, d = _chiral_bonds(n_cells, delta_sign)
    mat = np.zeros((2 * int(n_cells),) * 2, dtype=np.float64)
    mat[a, b] = mat[b, a] = _chiral_bond_weights(d, xi, J0)
    return jnp.asarray(mat)


def build_topological_spin_hamiltonian(
    n_cells: int,
    xi: float,
    mu: float = 0.0,
    *,
    J0: float = 1.0,
    delta_sign: int = 1,
) -> SpinHamiltonian:
    r"""Build Eq. (16) as a `gaussianx.operator.SpinHamiltonian` in Pauli convention (`pauli=True`).

    Since $\sigma_i^+ \sigma_j^- + \sigma_i^- \sigma_j^+ = \frac{1}{2}(\sigma_i^x \sigma_j^x + \sigma_i^y \sigma_j^y)$
    and `SpinHamiltonian` uses $H = -\frac{1}{2}\sum_{i\ne j} J_{ij}^{ab}\sigma_i^a\sigma_j^b - \sum_i h_i^a \sigma_i^a$,
    setting $J_{ij}^{xx} = J_{ij}^{yy} = -\frac{1}{2} J_{ij}$ and $h_i^z = \frac{\mu}{2}$ reproduces Eq. (16) exactly.
    """
    J_mat = chiral_spin_couplings(n_cells, xi, J0=J0, delta_sign=delta_sign)
    n_e = 2 * int(n_cells)
    # (1/4) sum_{i != j} J_ij (sx_i sx_j + sy_i sy_j) = -(1/2) sum_{i != j} J_xy[i, j] (...) with J_xy = -J / 2
    J_xy = -0.5 * J_mat
    J_zz = jnp.zeros_like(J_xy)
    h = jnp.zeros((n_e, 3), dtype=jnp.float64).at[:, 2].set(0.5 * float(mu))
    return SpinHamiltonian.xxz_exchange(J_xy, J_zz, h=h, pauli=True)


def build_topological_spin_operator_sum(
    n_cells: int,
    xi: float,
    mu: float = 0.0,
    *,
    J0: float = 1.0,
    delta_sign: int = 1,
) -> OperatorSum:
    r"""Build Eq. (16) as a universal `OperatorSum` for exact `gaussianx.fock.compile_operator` cross-checks."""
    J_mat = np.asarray(chiral_spin_couplings(n_cells, xi, J0=J0, delta_sign=delta_sign))
    n_e = 2 * int(n_cells)
    sx = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex128)
    sy = jnp.array([[0.0, -1j], [1j, 0.0]], dtype=jnp.complex128)
    sz = jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.complex128)

    # Local field term: -(mu/2) sum_i sigma_z^i
    sites_1 = jnp.arange(n_e, dtype=jnp.int32)[:, None]
    ops_1 = jnp.broadcast_to(sz, (n_e, 1, 2, 2))
    coeffs_1 = jnp.full((n_e,), -0.5 * float(mu), dtype=jnp.float64)
    H = local_spin_word(sites_1, ops_1, coeffs_1)

    # Pairwise XY exchange: J_{ij} (sp_i sm_j + sm_i sp_j) = (J_{ij}/2)(sx_i sx_j + sy_i sy_j)
    pairs = []
    weights = []
    for i in range(n_e):
        for j in range(i + 1, n_e):
            if abs(J_mat[i, j]) > 1e-15:
                pairs.append([i, j])
                weights.append(0.5 * J_mat[i, j])
    if pairs:
        sites_2 = jnp.asarray(pairs, dtype=jnp.int32)
        w_2 = jnp.asarray(weights, dtype=jnp.float64)
        n_p = len(pairs)
        H = (
            H
            + local_spin_word(sites_2, jnp.broadcast_to(sx, (n_p, 2, 2, 2)), w_2)
            + local_spin_word(sites_2, jnp.broadcast_to(sy, (n_p, 2, 2, 2)), w_2)
        )
    return H


def nearest_neighbor_fermion_gaussian_limit(
    n_cells: int,
    mu: float = 0.0,
    *,
    J0: float = 1.0,
    delta_sign: int = 1,
) -> tuple[FermionGaussian, float, float]:
    r"""Exact Jordan–Wigner `FermionGaussian` ground state of the $\xi \to 0^+$ dimerized XY limit.

    At $\xi \to 0^+$, $H_{\mathrm{spin}}$ reduces to decoupled nearest-neighbor dimers
    ($A_m \leftrightarrow B_m$ for $\delta > 0$, or $B_m \leftrightarrow A_{m+1}$ for $\delta < 0$),
    mapping without Jordan–Wigner strings to quadratic spinless fermions
    $H_{\mathrm{JW}} = \sum_{i,j} h_{ij} c_i^\dagger c_j + \frac{\mu N_e}{2}$ with
    $n_i = \frac{1 + \sigma_i^z}{2}$.

    Returns `(state, energy, avg_magnetization)` via `gaussianx.vqs.FermionGaussian.fermi_sea`.
    """
    n_e = 2 * int(n_cells)
    h_f = np.asarray(chiral_spin_couplings(n_cells, xi=0.0, J0=J0, delta_sign=delta_sign))
    h_f = h_f - float(mu) * np.eye(n_e, dtype=np.float64)
    evals = np.linalg.eigvalsh(h_f)
    n_occ = int(np.sum(evals < 0.0))
    state = FermionGaussian.fermi_sea(jnp.asarray(h_f), n_occ=n_occ)
    # Exact energy: sum_{occ} evals + 0.5 * mu * n_e
    energy = float(np.sum(evals[:n_occ]) + 0.5 * float(mu) * n_e)
    # Magnetization <sum sigma_z> / N_e = (2 n_occ - N_e) / N_e
    avg_mz = float((2 * n_occ - n_e) / n_e)
    return state, energy, avg_mz


@lru_cache(maxsize=64)
def _u1_sector_tables(n_emitters: int, n_up: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached bitmask basis `(masks, lookup)` for fixed magnetization sector `n_up` of `n_emitters` spins."""
    n = int(n_emitters)
    k = int(n_up)
    if not (0 <= k <= n):
        raise ValueError(f"n_up={k} out of range [0, {n}].")
    all_states = np.arange(1 << n, dtype=np.int32)
    pop = np.zeros(1 << n, dtype=np.int8)
    x = all_states.copy()
    for _ in range(n):
        pop += (x & 1).astype(np.int8)
        x >>= 1
    masks = all_states[pop == k]
    lookup = np.zeros(1 << n, dtype=np.int32)
    lookup[masks] = np.arange(len(masks), dtype=np.int32)
    return masks, lookup


@lru_cache(maxsize=64)
def _u1_exchange_solver(n_cells: int, n_up: int, delta_sign: int, dense: bool, m: int, max_restarts: int, tol: float):
    """Compiled `(weights, v0) -> (E0, psi0, residual)` for the chiral XY exchange in one `n_up` sector."""
    masks_np, lookup_np = _u1_sector_tables(2 * n_cells, n_up)
    masks, lookup = jnp.asarray(masks_np), jnp.asarray(lookup_np)
    a, b, _ = _chiral_bonds(n_cells, delta_sign)
    flips = jnp.asarray((1 << a) | (1 << b), dtype=masks.dtype)
    bit_a, bit_b = jnp.asarray(a), jnp.asarray(b)

    def matvec(weights: Array, psi: Array) -> Array:
        def add_bond(idx, acc):
            antiparallel = ((masks >> bit_a[idx]) ^ (masks >> bit_b[idx])) & 1 == 1
            dst = lookup[jnp.where(antiparallel, masks ^ flips[idx], masks)]
            return acc + weights[idx] * jnp.where(antiparallel, psi[dst], 0.0)

        return jax.lax.fori_loop(0, flips.size, add_bond, jnp.zeros_like(psi))

    def solve(weights: Array, v0: Array) -> tuple[Array, Array, Array]:
        if dense:
            evals, evecs = jnp.linalg.eigh(jax.vmap(lambda v: matvec(weights, v))(jnp.eye(v0.size, dtype=v0.dtype)))
            e0, psi = evals[0], evecs[:, 0]
        else:
            e0, psi = lanczos_ground_state_restarted(
                lambda v: matvec(weights, v), v0, m=m, max_restarts=max_restarts, tol=tol, reorth=False
            )
        return e0, psi, jnp.linalg.norm(matvec(weights, psi) - e0 * psi)

    return jax.jit(solve)


def solve_spin_chain_u1_sector(
    n_cells: int,
    n_up: int,
    xi: float,
    *,
    mu: float = 0.0,
    J0: float = 1.0,
    delta_sign: int = 1,
    dense_threshold: int = 512,
    m: int = 40,
    max_restarts: int = 6,
    tol: float = 1e-10,
    seed: int = 42,
    v0: Array | None = None,
    return_residual: bool = False,
) -> tuple[float, Array] | tuple[float, Array, float]:
    r"""Exact ground state `(E0, psi0)` of Eq. (16) in the fixed-$N_\uparrow$ sector.

    Dispatches to dense `jnp.linalg.eigh` for sector dimension $D \le$ `dense_threshold`
    and to matrix-free restarted Lanczos (`gaussianx.geometry.krylov.lanczos_ground_state_restarted`,
    started from `v0` or a seeded random vector) for larger sectors, e.g.
    $N_e = 20$, $N_\uparrow = 10$ with $D = 184{,}756$. With `return_residual=True`
    the eigen-residual $\|H\psi_0 - E_0\psi_0\|_2$ is appended.
    """
    n_cells, n_up = int(n_cells), int(n_up)
    delta_sign = 1 if delta_sign >= 0 else -1
    n_e = 2 * n_cells
    dim = math.comb(n_e, n_up)
    solver = _u1_exchange_solver(
        n_cells, n_up, delta_sign, dim <= int(dense_threshold), int(m), int(max_restarts), float(tol)
    )
    if v0 is None:
        v0 = jax.random.normal(jax.random.PRNGKey(seed), (dim,), dtype=jnp.float64)
    weights = jnp.asarray(_chiral_bond_weights(_chiral_bonds(n_cells, delta_sign)[2], xi, J0))
    e0, psi, residual = solver(weights, v0)
    energy = float(e0) - 0.5 * float(mu) * (2 * n_up - n_e)
    return (energy, psi, float(residual)) if return_residual else (energy, psi)


def spin_chain_correlations_u1(
    psi: Array,
    n_cells: int,
    n_up: int,
    *,
    ref_site: int = 8,
    max_r: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Connected spin–spin correlations $C_z(r)$ and $C_x(r) = C_y(r)$ from a fixed-$N_\uparrow$ eigenstate.

    Computes $C_\nu(r) = \langle \sigma_\nu^{s_0} \sigma_\nu^{s_0 + r} \rangle - \langle \sigma_\nu^{s_0}\rangle\langle \sigma_\nu^{s_0 + r}\rangle$
    with 0-based `ref_site` $s_0$ (`ref_site = 8` corresponds to site 9 in 1-based Fig. 4B of `1811.04390`).

    Returns `(r_vals, C_z, C_x)`.
    """
    n_e = 2 * int(n_cells)
    s0 = int(ref_site)
    r_lim = (n_e - 1 - s0) if max_r is None else min(int(max_r), n_e - 1 - s0)
    masks_np, lookup_np = _u1_sector_tables(n_e, int(n_up))
    masks_j = jnp.asarray(masks_np)
    lookup_j = jnp.asarray(lookup_np)
    psi_j = jnp.asarray(psi)
    prob = jnp.abs(psi_j) ** 2

    sz0 = jnp.where((masks_j >> s0) & 1, 1.0, -1.0)
    m0z = float(jnp.sum(prob * sz0))

    r_vals = np.arange(r_lim + 1, dtype=np.int64)
    cz = np.zeros(r_lim + 1, dtype=np.float64)
    cx = np.zeros(r_lim + 1, dtype=np.float64)
    cz[0] = 1.0 - m0z**2
    cx[0] = 1.0  # <sigma_x> = 0 in every fixed-Sz sector

    for r in range(1, r_lim + 1):
        sr = s0 + r
        szr = jnp.where((masks_j >> sr) & 1, 1.0, -1.0)
        mrz = float(jnp.sum(prob * szr))
        cz[r] = float(jnp.sum(prob * sz0 * szr)) - m0z * mrz
        v0b = (masks_j >> s0) & 1
        vrb = (masks_j >> sr) & 1
        valid = v0b != vrb
        flipped = masks_j ^ ((1 << s0) | (1 << sr))
        dst = lookup_j[jnp.where(valid, flipped, masks_j)]
        # <sx_i sx_j> = <sp_i sm_j + sm_i sp_j>
        cx[r] = float(jnp.sum(jnp.where(valid, jnp.conj(psi_j[dst]) * psi_j, 0.0)).real)

    return r_vals, cz, cx


def spin_chain_phase_diagram(
    n_cells: int,
    xi_grid: Sequence[float] | np.ndarray,
    mu_grid: Sequence[float] | np.ndarray,
    *,
    J0: float = 1.0,
    delta_sign: int = 1,
    m: int = 40,
    max_restarts: int = 6,
    tol: float = 1e-9,
) -> SpinChainPhaseDiagram:
    r"""Compute the exact $(\xi, \mu)$ ground-state magnetization phase diagram for Eq. (16).

    Uses $[H, \sum_i \sigma_i^z] = 0$: solves $E_0(N_\uparrow; \xi)$ once per
    $(\xi, N_\uparrow)$ for $N_\uparrow \in \{N, \dots, 2N\}$, warm-starting each
    $\xi$ from the previous eigenvector, and obtains the whole $\mu \ge 0$ axis from
    $\arg\min_{N_\uparrow} [E_0(N_\uparrow; \xi) - \mu(N_\uparrow - N)]$.
    """
    N = int(n_cells)
    xis = np.asarray(xi_grid, dtype=np.float64)
    mus = np.asarray(mu_grid, dtype=np.float64)
    n_ups = np.arange(N, 2 * N + 1)
    sec_e = np.zeros((len(xis), len(n_ups)), dtype=np.float64)
    residuals = np.zeros_like(sec_e)
    for j_k, k in enumerate(n_ups):
        psi = None
        for i_xi, xi_val in enumerate(xis):
            sec_e[i_xi, j_k], psi, residuals[i_xi, j_k] = solve_spin_chain_u1_sector(
                N, k, xi_val, J0=J0, delta_sign=delta_sign, m=m, max_restarts=max_restarts, tol=tol,
                seed=42 + int(k), v0=psi, return_residual=True,
            )

    # E(mu, xi, k) = E_0(xi, k) - mu (k - N); magnetization per spin (2k - N_e) / N_e
    best = np.argmin(sec_e[None] - mus[:, None, None] * (n_ups - N), axis=-1)
    return SpinChainPhaseDiagram(
        n_cells=N,
        n_emitters=2 * N,
        xi_grid=xis,
        mu_grid=mus,
        sector_energies=sec_e,
        sector_residuals=residuals,
        n_up_values=n_ups,
        magnetization=(n_ups / N - 1.0)[best],
    )


# ---------------------------------------------------------------------------
# Single-photon scattering (1 QE and 2 QEs) & super/subradiance
# ---------------------------------------------------------------------------


def scattering_1qe(
    k: Array | float,
    Delta: Array | float,
    J: Array | float = 1.0,
    delta: Array | float = 0.5,
    g: Array | float = 0.4,
    *,
    alpha: Array | float = 1.0,
    band: int = 1,
) -> tuple[Array, Array]:
    r"""Exact single-photon transmission and reflection amplitudes `(t, r)` for one QE (Eq. 20 of `1811.04390v2`).

    The QE couples to cavities $A_0$ and $B_0$ of the same unit cell with strengths
    $g\alpha$ and $g(1 - \alpha)$. Satisfies exact unitarity $|t(k)|^2 + |r(k)|^2 = 1$
    across both bands (`band = +1` upper, `band = -1` lower). The incident Bloch
    wave $e^{ikj}$ moves to the right for `band * sin(k) < 0`, where `(t, r)` are the
    causal amplitudes; $t(-k) = t(k)^*$, so the probabilities do not depend on the sign.
    """
    if band not in (1, -1):
        raise ValueError(f"band must be +1 or -1, got {band}.")
    k_arr = jnp.asarray(k, dtype=jnp.float64)
    J_f = jnp.asarray(J, dtype=jnp.float64)
    d_f = jnp.asarray(delta, dtype=jnp.float64)
    g2 = jnp.asarray(g, dtype=jnp.float64) ** 2
    a_f = jnp.asarray(alpha, dtype=jnp.float64)
    D_f = jnp.asarray(Delta, dtype=jnp.float64)

    fk = ssh_bloch_coupling(k_arr, J=J_f, delta=d_f)
    wk = jnp.abs(fk)
    phi = jnp.angle(fk)
    E = float(band) * wk

    t_num = (
        2j
        * J_f
        * (1.0 - d_f)
        * jnp.sin(k_arr)
        * (J_f * (1.0 + d_f) * (E - D_f) - g2 * a_f * (1.0 - a_f))
    )
    den = (
        2j * (J_f**2) * (1.0 - d_f**2) * (E - D_f) * jnp.sin(k_arr)
        + g2 * wk * (2.0 * a_f * (1.0 - a_f) * (jnp.exp(-1j * phi) - float(band)) + float(band))
    )
    r_num = -g2 * wk * float(band) * ((a_f + (1.0 - a_f) * float(band) * jnp.exp(-1j * phi)) ** 2)
    return t_num / den, r_num / den


def scattering_2qe(
    k: Array | float,
    Delta: Array | float,
    J: Array | float = 1.0,
    delta: Array | float = 0.5,
    g: Array | float = 0.1,
    x12: int = 2,
    *,
    band: int = 1,
) -> tuple[Array, Array]:
    r"""Exact single-photon transmission and reflection amplitudes `(t, r)` for two $AB$ QEs (Eq. 21 of `1811.04390v2`).

    QE 1 couples to $A_0$ and QE 2 couples to $B_{x_{12}}$ ($x_{12} \ge 0$). Computed via
    exact Fabry–Pérot composition of the single-sublattice scatterers, reproducing Eq. (21)
    and exact unitarity $|t(k)|^2 + |r(k)|^2 = 1$ to machine precision.
    """
    if band not in (1, -1):
        raise ValueError(f"band must be +1 or -1, got {band}.")
    k_arr = jnp.asarray(k, dtype=jnp.float64)
    J_f = jnp.asarray(J, dtype=jnp.float64)
    d_f = jnp.asarray(delta, dtype=jnp.float64)
    g2 = jnp.asarray(g, dtype=jnp.float64) ** 2
    D_f = jnp.asarray(Delta, dtype=jnp.float64)

    fk = ssh_bloch_coupling(k_arr, J=J_f, delta=d_f)
    wk = jnp.abs(fk)
    phi = jnp.angle(fk)
    E = float(band) * wk

    A_r = 2.0 * (J_f**2) * (1.0 - d_f**2) * (E - D_f) * jnp.sin(k_arr)
    D_term = g2 * wk + float(band) * 1j * A_r
    t1 = (float(band) * 1j * A_r) / D_term
    r1 = -(g2 * wk) / D_term
    r2 = r1 * jnp.exp(2j * (k_arr * int(x12) - phi))
    fp_den = 1.0 - r1 * r2
    t_tot = (t1 * t1) / fp_den
    r_tot = r1 + (t1 * t1 * r2) / fp_den
    return t_tot, r_tot


def find_subradiant_detunings(
    x12: int,
    J: float = 1.0,
    delta: float = 0.5,
    *,
    band: int = 1,
    n_scan: int = 2048,
) -> np.ndarray:
    r"""Find all interior-band super/subradiant detunings $\Delta_s$ solving $\sin[k(\Delta_s) x_{12} - \phi(\Delta_s)] = 0$."""
    if band not in (1, -1):
        raise ValueError(f"band must be +1 or -1, got {band}.")
    ks = np.linspace(1e-7, math.pi - 1e-7, int(n_scan))

    def cond_fn(k_val):
        phi = ssh_bloch_phase(k_val, J=J, delta=delta)
        return jnp.sin(k_val * int(x12) - phi)

    vals = np.asarray(cond_fn(jnp.asarray(ks)))
    roots_e: list[float] = []
    for i in range(len(ks) - 1):
        if vals[i] * vals[i + 1] <= 0.0:
            k_star, _, _ = bracketed(cond_fn, float(ks[i]), float(ks[i + 1]), xtol=1e-13, max_steps=100)
            if jnp.isfinite(k_star):
                e_star = float(band) * float(ssh_dispersion(float(k_star), J=J, delta=delta))
                roots_e.append(e_star)
    return np.sort(np.asarray(roots_e, dtype=np.float64))


def two_qe_eit_frequency(
    Delta: float,
    x12: int,
    J: float = 1.0,
    delta: float = -0.5,
    g: float = 0.1,
) -> float:
    r"""V-type EIT perfect-transmission frequency $\omega_{k,\mathrm{EIT}} = \frac{\omega_S \Gamma_A - \omega_A \Gamma_S}{\Gamma_A - \Gamma_S}$."""
    gamma_e = float(markov_decay_rate_single(Delta, J=J, delta=delta, g=g))
    j12, g12 = markov_coupling_ab(x12, Delta, J=J, delta=delta, g=g)
    w_s, w_a = Delta + j12, Delta - j12
    g_s, g_a = gamma_e + g12, gamma_e - g12
    return float((w_s * g_a - w_a * g_s) / (g_a - g_s))


__all__ = [
    "ContourDecomposition",
    "SingleQEBoundState",
    "SpinChainPhaseDiagram",
    "asymptotic_band_edge_decay",
    "build_ssh_bath_hamiltonian",
    "build_ssh_single_excitation_hamiltonian",
    "build_topological_spin_hamiltonian",
    "build_topological_spin_operator_sum",
    "chiral_localization_length",
    "chiral_spin_couplings",
    "disorder_bound_state_inv_length",
    "evolve_single_excitation",
    "evolve_single_excitation_expm",
    "exact_dipolar_coupling_midgap",
    "extended_edge_green_poles_1qe",
    "extended_edge_green_poles_2qe",
    "find_subradiant_detunings",
    "markov_coupling_ab",
    "markov_decay_rate_single",
    "markov_dipolar_midgap",
    "nearest_neighbor_fermion_gaussian_limit",
    "scattering_1qe",
    "scattering_2qe",
    "self_energy_aa",
    "self_energy_ab",
    "self_energy_single",
    "self_energy_single_deriv",
    "self_energy_two_qe",
    "single_qe_bound_state_wavefunction",
    "single_qe_contour_decomposition",
    "solve_single_qe_bound_states",
    "solve_spin_chain_u1_sector",
    "solve_two_qe_bound_states",
    "spin_chain_correlations_u1",
    "spin_chain_phase_diagram",
    "ssh_band_edges",
    "ssh_bloch_coupling",
    "ssh_bloch_phase",
    "ssh_branch_sqrt",
    "ssh_decay_root",
    "ssh_dispersion",
    "ssh_greens_aa",
    "ssh_greens_ab",
    "ssh_greens_ba",
    "ssh_group_velocity",
    "ssh_winding_number",
    "ssh_zak_phase",
    "two_qe_critical_detunings",
    "two_qe_eit_frequency",
]
