r"""Periodic **fermion** Ising chain, Lu et al. (arXiv:2006.03032), Eq. (13)."""

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian.fermions import paired_fock_return
from ..lattice import PeriodicLattice
from ..observable.spectra import cosine_filter, filtered_moment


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


@jax.jit
def filter_fock(
    occupations: Array,
    normal: Array,
    pairing: Array,
    partners: Array,
    times: Array,
    weights: Array,
    *,
    detuning: Array | float = 0.0,
) -> tuple[Array, Array, Array]:
    r"""Return total mean energy, filter weight and filtered energy per site.

    Target $E=E_\psi+\mathrm{detuning}$. Differentiate the product in time
    to insert $H$ in Eq. (17a), without dividing by individual overlaps.
    Nonpositive truncated filter weights yield NaN for the energy ratio.
    """
    mean = jnp.sum((occupations - 0.5) * normal, axis=-1)

    def amplitude(t):
        return paired_fock_return(occupations, normal, pairing, partners, t)

    a, da = jax.jvp(amplitude, (times,), (jnp.ones_like(times),))
    target = mean + detuning
    d = filtered_moment(a, target, times, weights)
    numerator = filtered_moment(1j * da, target, times, weights)
    return mean, d, numerator / (normal.size * jnp.where(d > 0, d, jnp.nan))


def quasiparticle_modes(n: int, g: float, h: float) -> tuple[Array, Array]:
    r"""One gap and occupation direction per Bogoliubov mode, including 0 and pi."""
    x, y = momentum_modes(PeriodicLattice.chain(n), g, h)
    # Each paired block contributes two modes; 0 and pi contribute one each.
    squared = x**2 + y**2
    gap = jnp.sqrt(jnp.where(squared == 0, 1, squared))
    return jnp.where(squared == 0, 0, gap), x / gap


def canonical_magnetization(n: int, g: float, h: float, beta: Array) -> Array:
    r"""Gibbs mean occupation per site (34), (B14) at inverse temperatures $\beta$."""
    gap, direction = quasiparticle_modes(n, g, h)
    polarization = direction * jnp.tanh(jnp.asarray(beta)[..., None] * gap / 2)
    return (1 - polarization.mean(axis=-1)) / 2


def filtered_magnetization(
    n: int, g: float, h: float, energy: Array, delta: float, *, x: float = 3.0
) -> tuple[Array, Array]:
    r"""Return (B12) magnetization per site and $2^{-N}\mathrm{tr} P_\delta(E)$.

    Use total energies, scale $N$ and float64. Restrict energies to the
    central band: Fourier cancellation and truncation can dominate small
    traces. Check convergence in x; ratios at the roundoff floor return NaN.
    """
    gap, direction = quasiparticle_modes(n, g, h)
    times, weights = cosine_filter(n, delta, x=x)
    angle = times[:, None] * gap / 2
    # Product rule inserts one centered occupation without dividing by cosines.
    trace, insertion = jax.jvp(
        lambda c: c.prod(axis=-1), (jnp.cos(angle),), (direction * jnp.sin(angle),)
    )
    mass = filtered_moment(trace, energy, times, weights)
    centered = filtered_moment(-0.5j * insertion / n, energy, times, weights)
    return 0.5 + centered / jnp.where(
        mass > 100 * jnp.finfo(mass.dtype).eps, mass, jnp.nan
    ), mass
