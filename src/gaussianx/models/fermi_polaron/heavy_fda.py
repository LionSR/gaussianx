r"""A static impurity in a three-dimensional Fermi sea, solved exactly with functional determinants.

The two-channel model of a Feshbach resonance of the width $k_F r^*$ of Schmidt, Knap, Ivanov, You, Cetina and Demler
(Rep. Prog. Phys. **81**, 024401 (2018), [`arXiv:1702.08587`](https://arxiv.org/abs/1702.08587)). Only s-waves
scatter. Numbers of equations and figures are those of version 2 of the preprint.

Units throughout this module are $\hbar = 2m = k_F = \epsilon_F = 1$, so $\epsilon_k = k^2$, the reduced mass is
$1/2$ and $T_F = 1$. The scattering length $a$ enters as `inv_a` $= 1/(k_F a)$ and the range as `r_star` $= k_F r^*$;
`r_star = 0` is the contact interaction.
"""

from __future__ import annotations

import cmath
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ... import solvers
from ...observable.fermion_fda import (
    chemical_potential_free_fermi,
    fda_ramsey_overlap,
    fda_spin_echo_overlap,
    fermi_dirac,
)
from ...quadrature import QuadratureGrid

# ---------------------------------------------------------------------------
# Scattering, energy and contact
# ---------------------------------------------------------------------------


def scattering_phase_shift(k: float | np.ndarray, inv_a: float, r_star: float = 0.0) -> np.ndarray:
    r"""Phase shift $\delta_k$ of the s-wave, with $k \cot\delta_k = -1/a - r^* k^2$.

    As in Fig. 3, $\delta_k \in [0, \pi]$ for $a < 0$, where $\delta_F > \pi/2$ is the mixed regime, and
    $\delta_k \in [-\pi, 0]$ for $a > 0$, where a bound state exists.
    """
    k = np.asarray(k, dtype=np.float64)
    delta = np.arctan2(k, -inv_a - r_star * k**2)
    return delta - math.pi if inv_a > 0.0 else delta


def bound_state_energy(inv_a: float, r_star: float = 0.0) -> float | None:
    r"""Energy $\epsilon_B = -\kappa^2$ of the bound state, $r^* \kappa^2 + \kappa = 1/a$, or `None` for $1/a \le 0$."""
    if inv_a <= 0.0:
        return None
    return -((2.0 * inv_a / (1.0 + math.sqrt(1.0 + 4.0 * r_star * inv_a))) ** 2)


def fumi_energy(inv_a: float, r_star: float = 0.0, *, include_bound_state: bool = False) -> float:
    r"""Energy shift of the Fermi sea from Fumi's theorem, $\Delta E = -\int_0^1 \frac{dE}{\pi} \delta(E)$ (Eq. (24)).

    For $a > 0$ this is the state without a bound fermion. `include_bound_state` moves one fermion from the Fermi
    edge into the bound state, which gives the ground state with the shift $\Delta E + \epsilon_B - \epsilon_F$.
    """
    grid = QuadratureGrid.gauss_legendre(256, 0.0, 1.0)
    k = grid.nodes
    shift = -float(np.sum(2.0 * k * grid.weights * scattering_phase_shift(k, inv_a, r_star))) / math.pi
    if include_bound_state and inv_a > 0.0:
        return shift + bound_state_energy(inv_a, r_star) - 1.0
    return shift


def tan_contact_heavy_impurity(inv_a: float) -> float:
    r"""Contact $C = -4\pi\, d\Delta E / d(1/a)$ of the ground state for $r^* = 0$ (adiabatic theorem, Eq. (43)).

    The phase shift has the derivative $\partial\delta_k / \partial(1/a) = k / (k^2 + a^{-2})$, and for $a > 0$ the
    bound state adds $8\pi / a$.
    """
    x = abs(inv_a)
    return 8.0 * (1.0 - x * math.atan2(1.0, x)) + 8.0 * math.pi * max(inv_a, 0.0)


def tan_ope_rf_tail(omega: float | np.ndarray, inv_a_i: float, inv_a_f: float) -> np.ndarray:
    r"""High-frequency tail of the spectrum between two contact interactions, Eq. (44).

    The area of this spectrum is $\pi$, as in Fig. 19.
    """
    w = np.asarray(omega, dtype=np.float64)
    contact = tan_contact_heavy_impurity(inv_a_i)
    return (inv_a_i - inv_a_f) ** 2 * contact / (4.0 * math.pi * w**1.5 * (inv_a_f**2 + w))


# ---------------------------------------------------------------------------
# Decay at long times from the theory of Toeplitz determinants
# ---------------------------------------------------------------------------


class ToeplitzRateResult(NamedTuple):
    r"""Rates $\gamma$ and frequencies $\omega$ of the two slowest terms $e^{-\gamma t - i\omega t}$ of the overlap.

    `symbol_root` is the zero of the symbol from which the second term follows. It is `nan`, like this term, if no
    zero was found.
    """

    gamma_leading: float
    omega_leading: float
    gamma_subleading: float
    omega_subleading: float
    symbol_root: complex


def toeplitz_symbol(energies: np.ndarray, inv_a: float, r_star: float, temperature: float) -> np.ndarray:
    r"""Symbol $\sigma(E) = 1 - n_F(E) + n_F(E)\, e^{2i\delta(E)}$ at energies $E \ge 0$, Eq. (35)."""
    energies = np.asarray(energies, dtype=np.float64)
    excess = energies - chemical_potential_free_fermi(temperature)
    occupation = 0.5 - 0.5 * np.tanh(0.5 * excess / max(temperature, 1e-300))  # half at the Fermi edge for T = 0
    return 1.0 - occupation + occupation * np.exp(2j * scattering_phase_shift(np.sqrt(energies), inv_a, r_star))


def toeplitz_log_symbol_unwrapped(
    energies: np.ndarray, inv_a: float, r_star: float, temperature: float
) -> np.ndarray:
    r"""$\ln \sigma(E)$, continued from $\ln \sigma(\infty) = 0$ down to low energies as in Fig. 14.

    The energies ascend, close enough to follow the phase, to a last one far above the Fermi edge.
    """
    symbol = toeplitz_symbol(energies, inv_a, r_star, temperature)
    phase = np.unwrap(np.angle(symbol[::-1]))[::-1]
    return np.log(np.maximum(np.abs(symbol), 1e-300)) + 1j * phase


@jax.jit
def _symbol_roots(
    starts: Array, mu: Array, temperature: Array, inv_a: Array, r_star: Array
) -> tuple[Array, Array]:
    r"""Complex zeros of $\sigma(E)\, (1 + e^{(E - \mu)/T})$ reached from `starts`, with their residuals."""

    def symbol(E):
        k, k_cot = jnp.sqrt(E), -inv_a - r_star * E
        return jnp.exp((E - mu) / temperature) + (k_cot + 1j * k) / (k_cot - 1j * k)

    roots, _, residuals = jax.vmap(lambda z: solvers.newton(symbol, z, atol=1e-12, max_steps=80))(starts)
    return roots, residuals


def toeplitz_rates(inv_a: float, r_star: float, temperature: float) -> ToeplitzRateResult:
    r"""Decay rates and frequencies of the overlap at long times, Eqs. (33)-(38).

    The leading term has $\gamma_L + i\omega_L = -\int_0^\infty \frac{dE}{2\pi} \ln\sigma(E)$. The next one follows
    from the zero $E_r$ of $\sigma$ in the complex plane that lies closest to the real axis:
    $\gamma_{SL} = \gamma_L + |\mathrm{Im}\, E_r|$ and
    $\omega_{SL} = \omega_L - \mathrm{sign}(\mathrm{Im}\, E_r)\, \mathrm{Re}\, E_r$.
    """
    mu = chemical_potential_free_fermi(temperature)
    # The panels shrink towards the threshold and towards the Fermi edge, where sigma vanishes if delta_F = pi / 2.
    k_max, k_edge = math.sqrt(max(mu + 40.0 * temperature, 4.0)), math.sqrt(max(mu, 0.0))
    steps = 0.5 ** np.arange(40)
    breaks = np.concatenate([np.linspace(0.0, k_max, 40), steps, k_edge - steps, k_edge + steps])
    grid = QuadratureGrid.composite_gauss_legendre(np.unique(breaks.clip(0.0, k_max)), 16)
    log_symbol = toeplitz_log_symbol_unwrapped(grid.nodes**2, inv_a, r_star, temperature)
    leading = complex(-np.sum(grid.weights * grid.nodes * log_symbol)) / math.pi

    # At low temperatures E_r = mu + i T (2 delta_F ± pi). Newton's method also starts from other points near mu.
    edge = max(mu, 0.15)
    phase = 2.0 * float(scattering_phase_shift(math.sqrt(edge), inv_a, r_star))
    first = complex(edge, temperature * (phase + (math.pi if inv_a > 0.0 else -math.pi)))
    width = math.pi * temperature
    starts = [first, complex(max(mu, 0.5), -first.imag)]
    starts += [complex(edge, y) for y in (width, -width, width / 3.0, -width / 3.0)]
    with jax.enable_x64():
        roots, residuals = _symbol_roots(jnp.asarray(starts), mu, temperature, inv_a, r_star)
        candidates = zip(roots.tolist(), residuals.tolist())
    # Other real roots are no zeros of sigma, but at unitarity with r* = 0 the first start is itself one.
    valid = [
        root
        for root, residual in candidates
        if residual < 1e-9 and root.real > -10.0 and (abs(root.imag) > 1e-8 or abs(root - first) < 1e-12)
    ]
    root = min(valid, key=lambda z: abs(z.imag), default=complex(math.nan, math.nan))
    return ToeplitzRateResult(
        gamma_leading=leading.real,
        omega_leading=leading.imag,
        gamma_subleading=leading.real + abs(root.imag),
        omega_subleading=leading.imag - math.copysign(1.0, root.imag) * root.real,
        symbol_root=root,
    )


# ---------------------------------------------------------------------------
# Overlaps in a spherical box
# ---------------------------------------------------------------------------


def build_radial_box_grid(
    *, box_radius: float = 250.0, k_dense: float = 2.4, k_max: float = 2000.0, n_uv: int = 100
) -> QuadratureGrid:
    r"""Radial momenta of a spherical box, with a coarse grid for the high ones.

    Up to $k_{\mathrm{dense}}$ these are the momenta $k_n = (n - 1/2)\pi / R$ of a box of the radius $R$, in which
    the first reflection returns after the time $R / k_F$. From there to $k_{\max}$, `n_uv` Gauss–Legendre points
    in the logarithm of the momentum carry the counterterm of the contact interaction and the high-frequency tail.
    """
    dk = math.pi / box_radius
    n_low = math.ceil(k_dense / dk)
    k_start = n_low * dk
    box = QuadratureGrid.uniform_midpoint(n_low, 0.0, k_start)
    tail = QuadratureGrid.log_gauss_legendre(n_uv, k_start, k_max)
    return QuadratureGrid(
        nodes=np.concatenate([box.nodes, tail.nodes]),
        weights=np.concatenate([box.weights, tail.weights]),
        domain=(0.0, tail.domain[1]),
    )


def build_anderson_fano_hamiltonian(grid: QuadratureGrid, inv_a: float, r_star: float = 0.0) -> np.ndarray:
    r"""Hamiltonian of one fermion that interacts with the impurity, for the radial momenta of `grid`.

    With $u_j = k_j \sqrt{2 w_j / \pi}$ and the counterterm $\Sigma_0 = \sum_j u_j^2 / k_j^2$ of this grid:

    - For $r^* > 0$ the state 0 is the molecule of the closed channel. It has the energy
      $(\Sigma_0 - 1/a) / r^*$ and the coupling $u_j / \sqrt{r^*}$ to the momentum $k_j$.
    - For $r^* = 0$ there are only the momenta, with the contact interaction $u u^T / (1/a - \Sigma_0)$.
    """
    k = grid.nodes
    u = k * np.sqrt(2.0 * grid.weights / math.pi)
    counterterm = np.sum((u / k) ** 2)
    if r_star == 0.0:
        return np.diag(k**2) + np.outer(u, u) / (inv_a - counterterm)
    h = np.diag(np.concatenate([[(counterterm - inv_a) / r_star], k**2]))
    h[0, 1:] = h[1:, 0] = u / math.sqrt(r_star)
    return h


def _eigenmodes(grid: QuadratureGrid, inv_a: float, r_star: float) -> tuple[Array, Array]:
    return jnp.linalg.eigh(jnp.asarray(build_anderson_fano_hamiltonian(grid, inv_a, r_star)))


def _occupations(energies: Array, temperature: float) -> Array:
    return fermi_dirac(energies, chemical_potential_free_fermi(temperature), temperature)


def _quench(
    grid: QuadratureGrid, inv_a: float, r_star: float, temperature: float, inv_a_init: float | None
) -> tuple[Array, Array, Array, Array]:
    """Initial and final energies, overlaps of the modes, and occupations of the initial ones."""
    e_f, v_f = _eigenmodes(grid, inv_a, r_star)
    if inv_a_init is None:
        # The free Fermi sea leaves the molecule empty, so only the rows of the momenta are needed. In the spin
        # echo the evolution in the middle then also stays there: the pulse flips the atom but not the molecule.
        e_i, overlap = jnp.asarray(grid.nodes**2), v_f[-grid.n_points :]
    else:
        e_i, v_i = _eigenmodes(grid, inv_a_init, r_star)
        overlap = v_i.T @ v_f
    return e_i, e_f, overlap, _occupations(e_i, temperature)


def heavy_polaron_ramsey(
    grid: QuadratureGrid,
    inv_a: float,
    r_star: float,
    temperature: float,
    times: np.ndarray,
    *,
    inv_a_init: float | None = None,
) -> Array:
    r"""Overlap $S(t) = \langle e^{i\hat{H}_i t} e^{-i\hat{H}_f t} \rangle_i$ after the interaction is switched on.

    The impurity does not interact before (Eq. (10)), or it has the scattering length of `inv_a_init` (Eq. (41)).
    """
    return fda_ramsey_overlap(*_quench(grid, inv_a, r_star, temperature, inv_a_init), times)


def heavy_polaron_spin_echo(
    grid: QuadratureGrid,
    inv_a: float,
    r_star: float,
    temperature: float,
    times: np.ndarray,
    *,
    inv_a_init: float | None = None,
) -> Array:
    r"""Spin echo of Eq. (11), with the initial states of `heavy_polaron_ramsey`.

    $$
    S_{SE}(t) = \langle e^{i\hat{H}_i t/2} e^{i\hat{H}_f t/2} e^{-i\hat{H}_i t/2} e^{-i\hat{H}_f t/2} \rangle_i
    $$
    """
    return fda_spin_echo_overlap(*_quench(grid, inv_a, r_star, temperature, inv_a_init), times)


def heavy_polaron_standard_ramsey(
    grid: QuadratureGrid, inv_a: float, r_star: float, temperature: float, times: np.ndarray
) -> Array:
    r"""Overlap $\langle e^{i\hat{H} t} \hat{P} e^{-i\hat{H}_0 t} \rangle$ after the interaction ends (Eq. (8)).

    $\hat{P}$ keeps the states without a molecule, which does not take part in this transition, so the overlap
    starts from $S(0) = 1 - \langle \hat{m}^\dagger \hat{m} \rangle$.
    """
    e_i, v_i = _eigenmodes(grid, inv_a, r_star)
    overlap = v_i[-grid.n_points :].T
    return fda_ramsey_overlap(e_i, grid.nodes**2, overlap, _occupations(e_i, temperature), times)


# ---------------------------------------------------------------------------
# Branches of the bosonization theory
# ---------------------------------------------------------------------------


def bosonization_fs_branch(
    times: np.ndarray, delta_f: float, delta_e: float, temperature: float, *, n_shift: int = 0
) -> np.ndarray:
    r"""Contribution of the Fermi surface at times $t > 0$, without its prefactor, Eq. (26).

    $$
    S_n(t) = e^{-i(\Delta E + n \epsilon_F) t} \left( \frac{\pi T}{\sinh \pi T t} \right)^{(\delta_F / \pi - n)^2}
    $$

    `n_shift` is $n$. For $T = 0$ the bracket is $1/t$.
    """
    t = np.asarray(times, dtype=np.float64)
    log_bracket = -np.log(t)
    if temperature > 0.0:
        x = math.pi * temperature * t
        log_bracket = math.log(2.0 * math.pi * temperature) - x - np.log1p(-np.exp(-2.0 * x))  # sinh would overflow
    return np.exp((delta_f / math.pi - n_shift) ** 2 * log_bracket - 1j * (delta_e + n_shift) * t)


def bosonization_fb_integral(times: np.ndarray, inv_a: float, r_star: float = 0.0) -> np.ndarray:
    r"""Contribution $\int_0^\infty \frac{dE}{\sqrt{E}} \sin^2\delta(E)\, e^{iEt}$ of the bottom of the band at $t > 0$.

    These are Eqs. (22) and (D13) without their prefactors. On the path $E = e^{i\theta} u^2 / t$, halfway between
    the real axis and the first pole of $\sin^2\delta(E)$ in the upper half plane, the oscillation becomes a decay.
    """
    t = np.asarray(times, dtype=np.float64)
    poles = np.roots([r_star**2, 2.0 * r_star * inv_a + 1.0, inv_a**2])
    theta = min([math.pi / 4.0, *(0.5 * np.angle(pole) for pole in poles if pole.imag > 0.0)])
    # The error of the trapezoidal rule in ln(u) falls like exp(-pi theta / step).
    step = 0.09 * theta
    u = np.exp(np.arange(-36.0, 0.5 * math.log(38.0 / math.sin(theta)), step))
    u2 = cmath.exp(1j * theta) * u**2
    energy = u2 / t[..., None]
    sin2 = energy / (energy + (inv_a + r_star * energy) ** 2)
    return 2.0 * step * cmath.exp(0.5j * theta) / np.sqrt(t) * np.sum(u * sin2 * np.exp(1j * u2), axis=-1)


__all__ = [
    "ToeplitzRateResult",
    "bosonization_fb_integral",
    "bosonization_fs_branch",
    "bound_state_energy",
    "build_anderson_fano_hamiltonian",
    "build_radial_box_grid",
    "fumi_energy",
    "heavy_polaron_ramsey",
    "heavy_polaron_spin_echo",
    "heavy_polaron_standard_ramsey",
    "scattering_phase_shift",
    "tan_contact_heavy_impurity",
    "tan_ope_rf_tail",
    "toeplitz_log_symbol_unwrapped",
    "toeplitz_rates",
    "toeplitz_symbol",
]
