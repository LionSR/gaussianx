r"""Landau model of the transition from a Bose polaron to a cluster (`arXiv:2306.09075` Sec. 6).

One Gaussian orbital per partial wave is kept of the Gaussian states of `beyond_bogoliubov`: a displacement $\phi$ and a
pair amplitude in the $s$ wave, and a pair amplitude in the $p$ wave. Both pair amplitudes follow from $\phi$ by
minimizing the energy, which leaves an explicit function of $\phi$ with a minimum for the polaron and one for the
cluster.

Reference: Christianen, Cirac and Schmidt, *Phase diagram for strong-coupling Bose polarons*,
*SciPost Phys.* **16**, 067 (2024), [`arXiv:2306.09075`](https://arxiv.org/abs/2306.09075).

Use `with jax.enable_x64():`, since the terms of the energy cancel close to the transition.
"""

from copy import replace
from dataclasses import dataclass
from functools import cache
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ... import solvers
from ._numerov import gaussian_scattering_length, interpolated_coupling
from .branches import first_order_point, smallest_slope, stable_branches


@cache
def _repulsion_table() -> tuple[np.ndarray, np.ndarray]:
    r"""Scattering lengths $a_B / L_U$ in ascending order and the couplings $m U$ that give them."""
    mU = np.geomspace(1e-5, 2500.0, 2500)
    return np.append(0.0, gaussian_scattering_length(0.5 * mU, xmax=6.5, nsteps=400)), np.append(0.0, mU)


def gaussian_repulsion_mU(aB_over_LU: float | np.ndarray) -> float | np.ndarray:
    r"""Coupling $m U$ for which $V_{BB}(r) = \frac{U}{2 L_U^2} e^{-r^2 / L_U^2}$ has a given $a_B / L_U$, up to 2.2."""
    return interpolated_coupling("a_B / L_U", aB_over_LU, _repulsion_table())


class _Coefficients(NamedTuple):
    """Integrals over the Gaussian orbitals (`2306.09075` App. C)."""

    S0: float  # norms of the orbitals in both partial waves
    S1: float
    T0: float  # kinetic energies
    V0: float  # field at the impurity
    U00: float  # repulsion in the s wave
    YL: float  # recoil of the impurity and repulsion, between s and p waves
    Y1: float  # energy of a pair in the p wave
    K1: float  # its interaction with the displaced bosons


def _coefficients(mu_r: float, M: float, sg: float, LU: float, U: float) -> _Coefficients:
    """The integrals for the exponents $5 \\sigma_g$ of the $s$ waves and $15 \\sigma_g / 2$ of the $p$ wave."""
    s0, s1, sqrt_pi = 5.0 * sg, 7.5 * sg, math.sqrt(math.pi)
    S1 = 3.0 * sqrt_pi / (8.0 * (2.0 * s1) ** 2.5)
    T1 = 15.0 * sqrt_pi / (32.0 * mu_r * (2.0 * s1) ** 3.5)
    TL = 3.0 * math.pi / (64.0 * M * (s0 + s1) ** 5)
    scale = U * math.pi * LU
    # Both contractions of the repulsion between the displaced bosons and a pair in the p wave.
    U10 = 3.0 / 16.0 * scale * s0**2 * (LU**2 * (s0 + s1) ** 2 + 8.0 * s0 * s1 * (s0 + s1)) ** -2.5
    U10p = 3.0 / 1024.0 * scale * (LU**2 + 2.0 * s0) / (s0**1.5 * s1**2.5) * (LU**2 + 2.0 * (s0 + s1)) ** -2.5
    U11 = 3.0 / 256.0 * scale / s1**5 * (LU**2 + 4.0 * s1) ** -3.5 * (s1**2 + (LU**2 + 2.0 * s1) ** 2 / 16.0)
    return _Coefficients(
        S0=sqrt_pi / (4.0 * (2.0 * s0) ** 1.5),
        S1=S1,
        T0=3.0 * sqrt_pi / (16.0 * mu_r * (2.0 * s0) ** 2.5),
        V0=1.0 / (4.0 * math.sqrt(2.0 * math.pi * (sg + s0) ** 3)),
        U00=scale / (256.0 * s0**3) * (LU**2 + 4.0 * s0) ** -1.5,
        YL=TL - U10,
        Y1=2.0 * S1 * T1 + 3.0 * U11,
        K1=2.0 * S1 * (U10p + U10 + TL),
    )


def _energy(c: _Coefficients, phi_norm: Array, g: Array, n0: Array) -> Array:
    r"""Energy at the coupling $g$, or NaN where the pair amplitudes have no minimum."""
    phi = phi_norm / jnp.sqrt(c.S0)
    one_boson = c.T0 + g * c.V0**2
    B1 = c.Y1 + c.K1 * phi**2
    A0 = 2.0 * c.S0 * one_boson + c.U00 + 4.0 * c.S0 * c.U00 * phi**2
    curvature = A0 * B1 - 3.0 * c.YL**2
    stable = curvature > 0.0
    pair = (3.0 * c.YL**2 - B1 * c.U00) * phi**2 / jnp.where(stable, curvature, 1.0)
    displaced = n0 * g + 2.0 * g * c.V0 * jnp.sqrt(n0) * phi + one_boson * phi**2
    E = displaced - c.S0 * (one_boson + 2.0 * c.U00 * phi**2) * pair * phi**2
    return jnp.where(stable, E, jnp.nan)


@jax.jit
def _stationary(c: _Coefficients, phi_norm: Array, lower: Array, n0: Array) -> tuple[Array, Array, Array]:
    r"""Coupling $g$ from `lower` to zero with $\partial E / \partial \phi = 0$, and $E$, $\partial E / \partial g$."""

    def solve(phi):
        g = solvers.bracketed(lambda g: jax.grad(_energy, argnums=1)(c, phi, g, n0), lower, 0.0)[0]
        return g, *jax.value_and_grad(_energy, argnums=2)(c, phi, g, n0)

    return jax.vmap(solve)(phi_norm)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class LandauBosePolaron:
    r"""Energy of an impurity in a Bose gas as a function of one order parameter (`2306.09075` Sec. 6).

    The orbitals have the exponents $\sigma_0 = \sigma_\phi = 5 \sigma_g$ and $\sigma_1 = 15 \sigma_g / 2$, with
    $\sigma_g = L_g^2 / 4$ for the range $L_g$ of the attraction. Coefficients are those of Eqs. (10)–(29) and App. C,
    after corrections of three misprints: $T_L$ instead of $T_L^2$ in $Y_L$ and $B_1$, $\sigma_0^2$ in the numerator of
    $U_{10}$, and a factor $S_0$ in Eq. (29). $B_1$ contains both contractions $U'_{10} + U_{10}$ of the repulsion.

    The order parameter `phi_norm` is $\phi \sqrt{S_0}$, whose square is the number of displaced bosons. `copy.replace`
    changes a parameter.
    """

    M_over_m: float
    aB_over_LU: float = 0.0  # scattering length of two bosons over the range of their repulsion
    L_U: float = 2.0
    sigma_g: float = 1.0
    m: float = 1.0

    @property
    def M(self) -> float:
        """Mass of the impurity."""
        return self.M_over_m * self.m

    @property
    def mu_r(self) -> float:
        """Reduced mass of the impurity and a boson."""
        return self.m / (1.0 + 1.0 / self.M_over_m)

    @property
    def U(self) -> float:
        r"""Coupling of $V_{BB}$ that gives the scattering length $a_B$."""
        return gaussian_repulsion_mU(self.aB_over_LU) / self.m

    def _constants(self) -> _Coefficients:
        return _coefficients(self.mu_r, self.M, self.sigma_g, self.L_U, self.U)

    @property
    def a_eff_minus(self) -> float:
        r"""Threshold $a_{\mathrm{eff},-}$ of the trimer (`2306.09075` Eqs. 19 and 28), $-\infty$ if there is none.

        The model holds for a weaker attraction, $a_{\mathrm{eff},-} < a_{\mathrm{eff}} < 0$.
        """
        c = self._constants()
        excess = 3.0 * c.YL**2 - c.Y1 * c.U00
        if excess <= 0.0:
            return -math.inf
        resonance = c.T0 * self.mu_r / (2.0 * math.pi * c.V0**2)
        return min(resonance * (1.0 - 2.0 * c.S0 * c.T0 * c.Y1 / excess), 0.0)

    def coupling_g(self, a_eff: float | Array) -> Array:
        r"""Effective separable coupling $g(a_{\mathrm{eff}})$ (`2306.09075` Eq. 16)."""
        c = self._constants()
        return 1.0 / (self.mu_r / (2.0 * math.pi * a_eff) - c.V0**2 / c.T0)

    def energy_coherent(self, phi_norm: Array, a_eff: float | Array, n0: float | Array) -> Array:
        r"""Energy without pair amplitudes and without repulsion (`2306.09075` Fig. 9, dashed)."""
        c, g = self._constants(), self.coupling_g(a_eff)
        phi = phi_norm / math.sqrt(c.S0)
        return g * n0 + 2.0 * g * c.V0 * jnp.sqrt(n0) * phi + (c.T0 + g * c.V0**2) * phi**2

    def energy_zero_repulsion(self, phi_norm: Array, a_eff: float | Array, n0: float | Array) -> Array:
        r"""Energy without repulsion up to the order $\phi^4$ (`2306.09075` Eq. 20, Fig. 9 solid)."""
        c, threshold = self._constants(), replace(self, aB_over_LU=0.0).a_eff_minus
        quartic = self.mu_r * c.T0**2 * phi_norm**4 / (2.0 * math.pi * c.V0**2 * c.S0 * (a_eff - threshold))
        return self.energy_coherent(phi_norm, a_eff, n0) - quartic

    def energy(self, phi_norm: Array, a_eff: float | Array, n0: float | Array) -> Array:
        r"""Energy as a function of the order parameter (`2306.09075` Eqs. 23–29, Figs. 10–12)."""
        return _energy(self._constants(), phi_norm, self.coupling_g(a_eff), n0)

    def stationary_states(self, n0: float) -> dict[str, np.ndarray]:
        r"""Extrema of the energy for rising `phi_norm`, up to a cluster at the threshold of the trimer.

        For every `"phi_norm"` there is at most one scattering length at which it is an extremum. Returned are the
        arrays `"inv_a"` of $1 / a_{\mathrm{eff}}$, the energy `"E"` and the density `"density"` of the bosons at the
        impurity, $\partial E / \partial g$, which rises with `"phi_norm"`. `stable_branches` separates the minima from
        the maxima.

        At a low density and a repulsion close to the critical one, some states before the last one can lie beyond the
        threshold, where the model does not hold. This raises `ValueError`.
        """
        c = self._constants()
        lower = (1.0 - 1e-9) * float(self.coupling_g(self.a_eff_minus))

        def states(phi_norm):
            g, E, density = (np.asarray(x) for x in _stationary(c, jnp.asarray(phi_norm), lower, n0))
            inv_a = 2.0 * math.pi / self.mu_r * (1.0 / g + c.V0**2 / c.T0)
            found = np.isfinite(g)
            if not found[: max(np.sum(found), 1)].all():
                raise ValueError(f"The model does not hold for n0 = {n0}: a state lies beyond the threshold of the trimer.")
            return np.stack([phi_norm, density, inv_a, E])[:, found]

        curve = states(np.geomspace(1e-3, 100.0, 500))
        # In the last of these steps, of 2.3%, 1/a changes by up to 5%, so 500 smaller ones find the end of the curve.
        curve[:, -1] = states(curve[0, -1] * np.linspace(1.0, 1.024, 500))[:, -1]
        return dict(zip(("phi_norm", "density", "inv_a", "E"), curve))

    def phase_boundaries(self, n0: float) -> dict[str, float]:
        r"""The $1 / a_{\mathrm{eff}}$ of the first-order transition and of the instability of the polaron.

        `"inv_a_first_order"` and `"inv_a_instability"` are NaN where the polaron turns into the cluster smoothly.
        `"inv_a_minus"` is the threshold $1 / a_{\mathrm{eff},-}$ of the trimer.
        """
        transition = instability = math.nan
        branches = stable_branches(**self.stationary_states(n0))
        if len(branches) == 2:
            transition, instability = first_order_point(*branches), float(branches[0].end["inv_a"])
        return {
            "inv_a_first_order": transition,
            "inv_a_instability": instability,
            "inv_a_minus": 1.0 / self.a_eff_minus,
        }

    def critical_point(self, n0: float) -> tuple[float, float]:
        r"""End point $(a_B / L_U, 1 / a_{\mathrm{eff}})$ of the first-order line (`2306.09075` Figs. 11, 12).

        The other parameters are those of the model. If there is no transition even at a weak repulsion, returns zero
        and NaN.
        """
        from scipy.optimize import brentq

        def slope(aB_over_LU):
            curve = replace(self, aB_over_LU=aB_over_LU).stationary_states(n0)
            return smallest_slope(curve["density"], curve["inv_a"])

        weak, strong = 0.01, 2.0
        if not slope(weak)[0] < 0.0:
            return 0.0, math.nan
        critical = brentq(lambda x: slope(x)[0], weak, strong, xtol=1e-6)
        return critical, slope(critical)[1]


__all__ = [
    "LandauBosePolaron",
    "gaussian_repulsion_mU",
]
