r"""Energy filters for the periodic **fermion** Ising chain of Lu et al. (arXiv:2006.03032), Eq. (13)."""

from functools import partial
from math import pi, sqrt

import jax
import jax.numpy as jnp
from jax import Array

from .. import solvers
from ..gaussian.fermions import paired_fock_return
from ..lattice import PeriodicLattice
from ..observable.spectra import cosine_filter, cosine_power, filtered_moment


def momentum_modes(chain: PeriodicLattice, g: float, h: float) -> tuple[Array, Array]:
    r"""Normal energy and real pairing coefficient of Appendix B in lattice order.

    Eq. (15) uses the conjugate of the lattice DFT (up to the site origin).
    The Fourier transform of the forward bond gives $g\cos q$ and $g\sin q$.
    Eq. (13) counts both directed terms even on the two-site ring.
    """
    if chain.dim != 1 or chain.n_sites % 2:
        raise ValueError("expected an even periodic chain")
    normal = chain.dispersion(J=-g if chain.is_dimer else -g / 2, mu=-h)
    q = jnp.asarray(chain.q_grid[:, 0])
    fixed = jnp.asarray(chain.q_neg_idx) == jnp.arange(chain.n_sites)
    return normal, jnp.where(fixed, 0, g * jnp.sin(q))


@partial(jax.jit, static_argnames=("delta", "scale"))
def filter_fock(
    occupations: Array, g: float, h: float, delta: float, *, scale: float | None = None, detuning: Array | float = 0.0
) -> tuple[Array, Array, Array]:
    r"""Mean energy, filter weight and filtered energy per site of momentum Fock states.

    For the binary `occupations` of shape (..., N), returns the total mean energy $E_\psi$, the weight
    $D = \langle\psi| P |\psi\rangle$ of Eq. (25) and the ratio (17a) for the observable $H/N$. The filter $P$ of
    [`cosine_filter`][gaussianx.observable.spectra.cosine_filter] is centered at the energy
    $E_\psi + \mathrm{detuning}$. Its `scale` $s$ is $N$ in Eq. (12), the default, and $r \sqrt N$ in Eq. (27).

    The derivative of the return amplitude in time inserts $H$, without a division by individual overlaps.
    The ratio is NaN where the truncated Fourier series gives no positive weight.
    """
    chain = PeriodicLattice.chain(occupations.shape[-1])
    normal, pairing = momentum_modes(chain, g, h)
    times, weights = cosine_filter(scale or chain.n_sites, delta)
    mean = jnp.sum((occupations - 0.5) * normal, axis=-1)

    def amplitude(t):
        return paired_fock_return(occupations, normal, pairing, chain.q_neg_idx, t)

    a, da = jax.jvp(amplitude, (times,), (jnp.ones_like(times),))
    weight = filtered_moment(a, mean + detuning, times, weights)
    numerator = filtered_moment(1j * da, mean + detuning, times, weights)
    return mean, weight, numerator / (chain.n_sites * jnp.where(weight > 0, weight, jnp.nan))


def quasiparticle_modes(n: int, g: float, h: float) -> tuple[Array, Array]:
    r"""One gap and occupation direction per Bogoliubov mode, including 0 and pi."""
    x, y = momentum_modes(PeriodicLattice.chain(n), g, h)
    # Each paired block contributes two modes; 0 and pi contribute one each.
    squared = x**2 + y**2
    gap = jnp.sqrt(jnp.where(squared == 0, 1, squared))
    return jnp.where(squared == 0, 0, gap), x / gap


def canonical_magnetization(n: int, g: float, h: float, beta: Array) -> Array:
    r"""Magnetization (34) per site in the Gibbs state, Eq. (B14), at the inverse temperatures $\beta$."""
    gap, direction = quasiparticle_modes(n, g, h)
    polarization = direction * jnp.tanh(jnp.asarray(beta)[..., None] * gap / 2)
    return (1 - polarization.mean(axis=-1)) / 2


@partial(jax.jit, static_argnames=("n", "g", "h", "delta"))
def filtered_magnetization(n: int, g: float, h: float, energy: Array, delta: float) -> tuple[Array, Array]:
    r"""Magnetization (34) per site under the energy filter, and the logarithm of the normalized trace of the filter.

    With the fraction $\hat M$ of occupied sites, returns $\mathrm{tr}(P \hat M) / \mathrm{tr} P$ and
    $\ln(2^{-N}\, \mathrm{tr} P)$ for the filter $P = \cos^M((H - E) / N)$ at the **total** energies $E$, with the
    power $M$ of [`cosine_power`][gaussianx.observable.spectra.cosine_power].

    In the Fourier series (B12) large terms cancel where the trace is small. This function adds the
    lobes of the filter around the energies $E_k = E + k \pi N$ instead, and each of them is an integral,

    $$
    2^{-N}\, \mathrm{tr} P = \sum_k \int \frac{\mathrm{d}t}{2\pi}\, F(z)\, e^{z E_k}
    \prod_i \cosh\frac{z \epsilon_i}{2}, \qquad z = \beta_k + i t,
    \qquad F(z) = \int_{-\pi N/2}^{\pi N/2} \mathrm{d}x\, e^{z x} \cos^M(x/N),
    $$

    with the gaps $\epsilon_i$ of the modes. The inverse temperature $\beta_k$ is the point on the real axis
    where the integrand is stationary. On the line through it the integrand is largest at $t = 0$, and nothing cancels.

    The integrals end at $t = 12 / \delta$. For energies $E$ inside of the spectrum, the error is of the order of the
    rounding errors if $M \ge 16$. It grows for smaller powers, to $5 \times 10^{-4}$ in the magnetization for $M = 2$.
    """
    gap, direction = quasiparticle_modes(n, g, h)
    power, period = cosine_power(n, delta), pi * n
    size = sqrt(g**2 + h**2)  # root mean square of the gaps
    spread = sqrt(n * size**2 / 4 + delta**2)  # of the energies in the filtered state, at most
    # Trapezoidal rule for t > 0. The integrand at -t is the complex conjugate of the one at t. It decreases like
    # exp(-(delta t)^2 / 2), and a step of 2 / (3 spread) resolves its oscillations.
    times = jnp.linspace(0, 12 / delta, int(18 * spread / delta) + 2)
    steps = jnp.full_like(times, times[1] / pi).at[0].multiply(0.5)

    def mismatch(u, E):
        """Derivative in beta = M tan(u) / n of the logarithm of the integrand at t = 0, where n u is that of ln F."""
        return n * u + E + 0.5 * gap @ jnp.tanh(0.5 * power / n * jnp.tan(u) * gap)

    def lobe(E):
        u = solvers.bracketed(mismatch, -1.57, 1.57, E, xtol=1e-6)[0]
        u = jnp.where(jnp.isfinite(u), u, -jnp.copysign(1.57, E))  # a lobe outside the spectrum, of no weight
        beta = power / n * jnp.tan(u)
        x = delta * jnp.cos(u) * jnp.linspace(-9, 9, 73)  # distance from the maximum of the integrand of F
        inside = jnp.abs(u + x / n) < pi / 2
        exponent = beta * x + power * jnp.log(jnp.where(inside, jnp.cos(u + x / n), 1))
        largest = jnp.max(exponent, where=inside, initial=-jnp.inf)
        F = jnp.exp(1j * jnp.outer(times, x)) @ jnp.where(inside, jnp.exp(exponent - largest), 0) * (x[1] - x[0])
        # Every factor cosh(z gap / 2) is divided by its value at t = 0.
        angle, tilt = times[:, None] * gap / 2, jnp.tanh(beta * gap / 2)
        cosine, sine = jnp.cos(angle), jnp.sin(angle)
        factors = cosine + 1j * tilt * sine
        product, polarization = jax.jvp(
            lambda f: f.prod(axis=-1), (factors,), (direction / n * (tilt * cosine + 1j * sine),)
        )
        wave = F * jnp.exp(1j * times * (E + n * u))
        trace, polarization = steps @ (wave * product).real, steps @ (wave * polarization).real
        log_cosh = jnp.logaddexp(beta * gap / 2, -beta * gap / 2) - jnp.log(2)
        return largest + beta * (E + n * u) + log_cosh.sum(), trace, (trace - polarization) / 2

    def lobes(E):
        images = int(1 + size / (2 * pi))
        E = E - period * jnp.round(E / period) + period * jnp.arange(-images, images + 1)
        exponent, trace, magnetization = jax.vmap(lobe)(E)
        weight = jnp.exp(exponent - exponent.max())
        return weight @ magnetization / (weight @ trace), exponent.max() + jnp.log(weight @ trace)

    energy = jnp.asarray(energy)
    result = jax.lax.map(lobes, energy.ravel(), batch_size=16)
    return jax.tree.map(lambda values: values.reshape(energy.shape), result)
