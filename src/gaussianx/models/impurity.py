r"""Ohmic spin–boson model, and the anisotropic Kondo model that maps to it (`1707.05902v1`, Sec. IV).

In the sector of even parity a transformation removes the spin, and an `operator.SpinBoson` of the oscillators
remains. Their state is a pure `vqs.BosonGaussian`: `minimizers.minimize` finds the ground state, and the drivers
`driver.ImaginaryTime` and `driver.RealTime` evolve a state. The mean parity of a Gaussian state is positive, so take
$\Delta \ge 0$ and $J_\perp \ge 0$. A rotation of the spin about $z$ changes the sign of $\Delta$.
"""

import jax.numpy as jnp
from jax import Array
from jax.scipy.special import gammainc

from ..gaussian import bosons
from ..operator import SpinBoson
from ..vqs import BosonGaussian


def ohmic(N_b: int, alpha: float, Delta: float, omega_c: float = 1.0) -> SpinBoson:
    r"""Return the model of Sec. IV E, whose modes lie at equal distances up to the cutoff.

    $$
    k_n = \frac{n \omega_c}{N_b} , \qquad g_n = \sqrt{\frac{2 \alpha \omega_c k_n}{N_b}} , \qquad n = 1, \dots, N_b .
    $$

    Around $\alpha = 2$ and $\Delta = \omega_c$ the energy has two minima. One is found from the vacuum, the other one
    from `BosonGaussian.coherent(g / (2 * k))`, the ground state for $\Delta = 0$.
    """
    spacing = omega_c / N_b
    k = spacing * jnp.arange(1, N_b + 1)
    return SpinBoson(k, jnp.sqrt(2 * alpha * spacing * k), Delta)


def kondo(N_b: int, J_perp: float, J_parallel: float, omega_c: float = 1.0) -> tuple[SpinBoson, BosonGaussian]:
    r"""Return the spin–boson model of a Kondo impurity, and the state of a free Fermi sea in it.

    The model has $\alpha = (1 - J_\parallel / 4\pi)^2$ and $\Delta = J_\perp / (2\pi l_c)$, where Eq. (113) relates the
    short-distance cutoff $l_c$ of the fermions to $\omega_c$. The state is $U_1^\dagger |-\rangle |\mathrm{FS}\rangle$
    with the transformation $U_\gamma$ above Eq. (83), a product of coherent states.
    """
    k, g, _ = ohmic(N_b, 1.0, 0.0, omega_c)
    l_c = -jnp.log1p(-jnp.exp(-jnp.sum(k[0] / k))) / k[0]
    model = SpinBoson(k, (1 - J_parallel / (4 * jnp.pi)) * g, J_perp / (2 * jnp.pi * l_c))
    return model, BosonGaussian.coherent(g / (2 * k))


def magnetization(state: BosonGaussian) -> Array:
    r"""Return $m_x = -\langle \sigma_x \rangle$ of the spin (Eq. 114), which is the mean parity of the oscillators."""
    return jnp.exp(-bosons.parity_exponent(state.Delta_R, state.Gamma_b) / 2)


def projection_error(state: BosonGaussian, Delta: float) -> Array:
    r"""Return the squared norm $\mathcal{N}_\perp$ of $H |\Psi\rangle$ outside of the tangent space (Eq. 115).

    Quadratic operators do not leave the tangent space of a Gaussian state. The parity reflects the displacement of the
    state. Counted as excitations of the original state, the reflected state has a Poisson distribution of mean
    $s = \Delta_R^{\mathsf{T}} \Gamma_b^{-1} \Delta_R$. Three or more excitations lie outside, so that
    $\mathcal{N}_\perp = (\Delta^2 / 4) P(n \ge 3)$.
    """
    return Delta**2 / 4 * gammainc(3.0, bosons.parity_exponent(state.Delta_R, state.Gamma_b))


def spin_density(state: BosonGaussian, k: Array, radius: Array) -> Array:
    r"""Return the spin density $\rho^+_\mathrm{spin}(r)$ of the Kondo model for an impurity with spin up (Eq. 117).

    For spin down it has the opposite sign. The paper's $\lambda$ is $\sigma \Delta_R / 2$.
    """
    x, p = jnp.split(state.Delta_R, 2)
    weight = jnp.sqrt(k / (2 * k[0]))
    phase = radius[..., None] * k
    return -k[0] / jnp.pi * (jnp.cos(phase) @ (1 - weight * x) + jnp.sin(phase) @ (weight * p))
